import json

import numpy as np
import pandas as pd
import pytest

from query_data_predictor import react_ida_gonogo as g


def _table(n=60, seed=0):
    rng = np.random.default_rng(seed)
    flags = np.where(np.arange(n) % 5 == 0, '[SYN, ACK]', '[ACK]')
    return pd.DataFrame({
        'eth_dst': rng.choice(['aa', 'bb'], n),
        'eth_src': rng.choice(['cc', 'dd'], n),
        'highest_layer': np.where(np.arange(n) % 3 == 0, 'HTTP', 'TCP'),
        'info_line': [f'{80 + i % 4}→{1000 + i} {f} Seq=0' for i, f in enumerate(flags)],
        'ip_dst': rng.choice(['10.0.0.1', '10.0.0.2', '10.0.0.3'], n),
        'ip_src': np.where(np.arange(n) < n // 2, '10.0.0.9', '10.0.0.8'),
        'length': rng.choice([60, 74, 1500], n).astype(float),
        'number': np.arange(1, n + 1),
        'sniff_timestamp': [f'2010-01-01 02:{i // 10:02d}:00' for i in range(n)],
        'tcp_dstport': (80 + np.arange(n) % 4).astype(float),
        'tcp_srcport': (1000 + np.arange(n)).astype(float),
        'tcp_stream': (np.arange(n) // 6).astype(float),
    })


def _filters(*atoms):
    return json.dumps({'list': [{'field': f, 'term': t, 'condition': c} for f, t, c in atoms]})


def _write_repo(tmp_path):
    raw = tmp_path / 'raw_datasets'
    raw.mkdir(parents=True)
    for p in (1, 2, 3, 4):
        _table(seed=p).to_csv(raw / f'{p}.tsv', sep='\t')
    syn = ('info_line', 'syn, ack', 16)
    src = ('ip_src', '10.0.0.9', 8)
    # display_id -> (filters, grouping)
    displays = {
        1: (_filters(), []), 2: (_filters(), ['info_line']), 3: (_filters(syn), []),
        4: (_filters(syn, src), []), 5: (_filters(syn), []),
        6: (_filters(), []), 7: (_filters(src), []), 8: (_filters(src), ['highest_layer']),
        9: (_filters(), []), 10: (_filters(syn), []),
    }
    drows = [dict(display_id=i, filtering=f, sorting='{"list":[]}',
                  grouping=json.dumps({'list': [{'field': x, 'groupPriority': 0} for x in gr]}),
                  aggregations='null', data_layer='', granularity_layer='', projected_fields='',
                  session_id=0, user_id=0, project_id=1, solution='True') for i, (f, gr) in displays.items()]
    a = lambda aid, typ, params, sid, uid, parent, child, sol: dict(
        action_id=aid, action_type=typ, action_params=json.dumps(params), session_id=sid, user_id=uid,
        project_id=1, creation_time='2016-08-14 12:00:00', parent_display_id=parent, child_display_id=child,
        solution=sol)
    arows = [
        # Session 1 (user 1): group on info_line, filter SYN/ACK, add a source filter, then drop it.
        a(1, 'group', {'field': 'info_line', 'aggregations': [], 'groupPriority': 0}, 1, 1, 1, 2, True),
        a(2, 'filter', {'field': 'info_line', 'term': 'syn, ack', 'condition': 16}, 1, 1, 2, 3, True),
        a(3, 'filter', {'field': 'ip_src', 'term': '10.0.0.9', 'condition': 8}, 1, 1, 3, 4, True),
        a(4, 'sort', {'field': 'number', 'direction': 'asc'}, 1, 1, 4, 5, True),
        # Session 2 (user 2): filter on source, then group; never filters SYN/ACK.
        a(5, 'filter', {'field': 'ip_src', 'term': '10.0.0.9', 'condition': 8}, 2, 2, 6, 7, False),
        a(6, 'group', {'field': 'highest_layer', 'aggregations': [], 'groupPriority': 0}, 2, 2, 7, 8, False),
        # Session 3 (user 3): goes straight to SYN/ACK.
        a(7, 'filter', {'field': 'info_line', 'term': 'syn, ack', 'condition': 16}, 3, 3, 9, 10, True),
    ]
    sess = tmp_path / 'session_repositories'
    sess.mkdir()
    pd.DataFrame(arows).to_csv(sess / 'actions.tsv', sep='\t', index=False)
    pd.DataFrame(drows).to_csv(sess / 'displays.tsv', sep='\t', index=False)
    return tmp_path


def test_contains_is_case_insensitive_substring_and_order_ops_handle_text():
    p = g.Project(1, _table())
    m = p.mask_atom(g.Atom('info_line', 'contains', 'syn, ack'))
    assert m.sum() == 12 and m[0] and not m[1]
    assert p.mask_atom(g.Atom('highest_layer', 'contains', '*http*')).sum() == 20
    assert p.mask_atom(g.Atom('tcp_stream', 'ge', '5')).sum() == 30
    assert p.mask_atom(g.Atom('ip_src', 'ge', 'zzz')).sum() == 0  # analysts did this; no crash
    assert p.mask_atom(g.Atom('length', 'eq', 'not-a-number')).sum() == 0


def test_label_is_last_filtered_display_and_arrival_is_first_reach(tmp_path):
    projects, sessions = g.load(_write_repo(tmp_path))
    by_id = {s.session_id: s for s in sessions}
    lab = g.label(by_id[1], projects[1].n)
    # The last display drops back to SYN/ACK only, which the session first reached at action 2.
    assert [a.field for a in lab.filters] == ['info_line']
    assert lab.arrival == 1
    assert lab.mask.sum() == 12
    assert g.label(by_id[3], projects[1].n).arrival == 0


def test_methods_only_see_the_prefix(tmp_path):
    projects, sessions = g.load(_write_repo(tmp_path))
    s = next(x for x in sessions if x.session_id == 1)
    altered = [g.Step('filter', 'ip_dst', (), (), np.zeros(projects[1].n, dtype=bool))] * 3
    for name in ['current', 'insight_context', 'predicate_relax', 'attention_belief', 'implicit_labels', 'random']:
        for L in range(len(s.steps) + 1):
            ctx_a = g.Context(projects[1], s.steps[:L], [], np.random.default_rng([1, L]))
            ctx_b = g.Context(projects[1], (s.steps[:L] + altered)[:L], [], np.random.default_rng([1, L]))
            a = [c.mask.tobytes() for c in g.METHODS[name](ctx_a, 5)]
            b = [c.mask.tobytes() for c in g.METHODS[name](ctx_b, 5)]
            assert a == b, (name, L)


def test_predicate_relax_anticipates_a_filter_on_the_grouped_attribute(tmp_path):
    projects, sessions = g.load(_write_repo(tmp_path))
    s = next(x for x in sessions if x.session_id == 1)
    lab = g.label(s, projects[1].n)
    ctx = g.Context(projects[1], s.steps[:1], [], np.random.default_rng(0))  # after "group by info_line"
    best = max(g.jaccard(c.mask, lab.mask) for c in g.m_predicate_relax(ctx, 5))
    assert best == 1.0


def test_crowd_leaves_out_the_users_own_sessions(tmp_path):
    projects, sessions = g.load(_write_repo(tmp_path))
    labels, points = g.evaluate(projects, sessions, ['crowd'], 5)
    first = points[(points.session_id == 1) & (points.observed == 0)].iloc[0]
    assert first.jk == 1.0  # user 3's endpoint is the same destination
    alone = g.evaluate(projects, [s for s in sessions if s.session_id != 3], ['crowd'], 5)[1]
    first = alone[(alone.session_id == 1) & (alone.observed == 0)].iloc[0]
    assert first.jk < 1.0


def test_llm_reply_parsing_drops_malformed_filters():
    reply = 'Sure: [[{"field": "info_line", "op": "contains", "term": "SYN"}], [{"field": "bogus", "op": "eq", "term": 1}], {"x": 1}]'
    assert g._parse_llm(reply) == [(g.Atom('info_line', 'contains', 'SYN'),)]
    assert g._parse_llm('no json here') == []


def test_cli_writes_outputs_and_never_overwrites(tmp_path, capsys):
    data = _write_repo(tmp_path / 'data')
    out = tmp_path / 'out'
    assert g.main(['--data', str(data), '--output', str(out)]) == 0
    for name in ('labels.csv', 'points.csv', 'summary.csv', 'summary.md', 'config.json'):
        assert (out / name).exists()
    points = pd.read_csv(out / 'points.csv')
    assert (points.steps_before >= 1).all()
    assert g.main(['--data', str(data), '--output', str(out)]) == 1
