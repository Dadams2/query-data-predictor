"""Data-analysis exploration logs (OLAP and Tableau) in the `exploration_logs` action vocabulary.

Three public logs of analysts exploring a cube or a visualisation tool, each
read into `RawSession`s like the readers in `exploration_logs`, so that
`exploration_logs.annotate` classifies their steps:

    dopan    DOPAN OLAP explorations (Djedaini, Chanson, Marcel et al.;
             github.com/Blobfish-LIFAT/IM-OLAP-Sessions). 32 MDX explorations
             of INSEE census cubes by MSc students, each with a self-chosen,
             free-text goal title (French). A query's state is its cube (the
             table), its slicer members as one predicate per dimension level
             (`eq` for one member, `in` for several) and the levels it is
             drilled to (the grouping; the top 'Tout' level is not grouping).
             Measures are the projection, so a measure change is a `view`.
             Rows: the number of cells in the result, as logged in the
             repository's per-query metrics (the fact data is not public, so
             there is no replay and no `unusual`). Gap from the MDX log
             timestamps. Each step's `task` is the agreed expert focus label
             of the query ('focused', 'unfocused', or '' if unlabelled);
             `dopan_query_labels` returns all four label sets.
    ipums    IPUMS OLAP student sessions (bundled in the same repository,
             unattributed). 215 sessions over one IPUMS census cube by students of five
             courses, each answering one of a set of numbered questions (the
             question texts are not in the repository). State as for DOPAN:
             cube, filter members per level, and the levels not at their ALL
             level. Measures are the projection. No result sizes and no
             per-query timestamps, so no size, sel or gap. Each step's `task`
             is 'representative' for the query the student named as the
             session's representative query (191 sessions), else ''.
    tableau  Tableau logs of Battle & Heer, "Characterizing Exploratory Visual
             Analysis" (EuroVis 2019; github.com/leibatt/characterizing-eva-
             tableau). 192 task sessions: 48 participants, each on one of
             three datasets, four tasks each (t1-t3 focused questions, t4
             open-ended). Participant ids repeat across datasets, so the
             user is 'dataset/id'. Each
             worksheet is a table, so moving to another worksheet is a
             `switch`, a new worksheet a `restart` and a duplicated one a
             `view` (same predicates and grouping). Filters are predicates:
             categorical quick filters with their selected values (`in`), and
             filters logged without values as (field, 'filter', 'v<k>'), where
             k counts the edits of that filter, so an edit is a `pivot`.
             Fields on shelves that are not aggregated are the grouping (date
             parts and bins included as 'year(field)', 'bin(field)'); measures
             are the projection. Map zoom and pan are views. Gap from the
             event timestamps; no result sizes (the datasets are not in the
             repository). Each step's `task` is the session's task id.

Session goals (`dopan_goals`, `ipums_goals`, `tableau_goals`) are returned
as data frames with one row per session: the DOPAN goal title, cube, the
curators' comment and expertise grades (the titles are partly the curators'
descriptions of the exploration after the fact, and the comments mark
explorations done together or in parallel); the IPUMS question id and representative query; the
Tableau task, the participant's answer type with its text and grading, and
the goal attribute sets per task (`prompt_states.json`).

    python -m query_data_predictor.logs_analysis --output artifacts/<new-dir> \\
        --dopan data/dopan --ipums data/ipums --tableau data/tableau
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import logging
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from .exploration_logs import Atom, RawSession, RawStep, State, annotate, CHANNELS

logger = logging.getLogger(__name__)


def _root(path, marker: str) -> Path:
    """The snapshot directory holding `marker`: `path` itself, or the one unpacked under `path/raw/`."""
    path = Path(path)
    if (path / marker).exists():
        return path
    hits = sorted(glob.glob(str(path / 'raw' / '*' / marker)))
    if not hits:
        raise FileNotFoundError(f'{marker} not found under {path}')
    return Path(hits[0][:-len(marker)])


def _bare(name: str) -> str:
    """'[Dim.Hier].[Level]' -> 'Dim.Hier.Level'."""
    return '.'.join(p.strip('[]') for p in re.split(r'\]\.\[', name))


def _member_atoms(pairs) -> frozenset:
    """(level, member) pairs -> one predicate per level: eq for one member, in for several."""
    by: dict[str, set] = {}
    for level, value in pairs:
        by.setdefault(level, set()).add(value)
    return frozenset(Atom(f, 'eq', next(iter(v))) if len(v) == 1 else Atom(f, 'in', ','.join(sorted(v)))
                     for f, v in by.items())


# ------------------------------------------------------------------ DOPAN

DOPAN = 'data/logs/dopan_converted'


def _semicolon_csv(path: Path) -> list[dict]:
    text = path.read_text(encoding='utf-8', errors='replace').replace('\r\n', '\n').replace('\r', '\n')
    return list(csv.DictReader(text.splitlines(), delimiter=';'))


def _dopan_times(root: Path) -> dict[int, float]:
    times = {}
    for f in glob.glob(str(root / 'data' / 'logs' / 'dopan' / 'json' / '*.json')):
        for q in json.loads(Path(f).read_text(encoding='utf-8'))['queries']:
            times[int(q['id'])] = pd.Timestamp(q['datetime'].replace(',', '.')).timestamp()
    return times


def dopan_query_labels(path) -> pd.DataFrame:
    """Per-query labels: agreed focus label, and the three annotators' labels ('1', '0', 'NA' or '')."""
    root = _root(path, DOPAN)
    lab = root / 'data' / 'labels' / 'dopan'
    out: dict[str, dict] = {}
    for fname, cols in [('metricScoresWithSalimAndIandryLabels.csv', {'salimLabel': 'salim', 'iandryLabel': 'iandry',
                                                                        'NoC': 'cells'}),
                        ('dopanCleanLogWithVeronikaLabels-FOCUS.csv', {'veronikaLabel': 'veronika'}),
                        ('agreedMetricsWithLabels.csv', {'label': 'agreed'})]:
        f = lab / fname
        if not f.exists():
            continue
        for r in _semicolon_csv(f):
            d = out.setdefault(r['qid'], {})
            for src, dst in cols.items():
                d[dst] = r.get(src, '')
    rows = []
    for qid, d in out.items():
        stem, pos = qid.rsplit('-', 1)
        rows.append(dict(session=stem.removesuffix('.log'), position=int(pos), **d))
    cols = ['session', 'position', 'cells', 'agreed', 'veronika', 'salim', 'iandry']
    df = pd.DataFrame(rows).reindex(columns=cols).fillna('')
    return df.sort_values(['session', 'position']).reset_index(drop=True)


def read_dopan(path) -> list[RawSession]:
    root = _root(path, DOPAN)
    times = _dopan_times(root)
    labels = dopan_query_labels(root).set_index(['session', 'position'])
    focus = {'1': 'focused', '0': 'unfocused'}
    out = []
    for f in sorted(glob.glob(str(root / DOPAN / '*.json'))):
        d = json.loads(Path(f).read_text(encoding='utf-8'))
        sid = Path(f).name.removesuffix('.log.json')
        raw = RawSession('dopan', sid, str(d['user']))
        for i, q in enumerate(d['queries']):
            grouping = tuple(sorted(_bare(g) for g in q['groupBySet'] if not g.endswith('.[Tout]')))
            atoms = _member_atoms((_bare(s['level']), s['value']) for s in q['selection'])
            rows, task = math.nan, ''
            if (sid, i) in labels.index:
                lab = labels.loc[(sid, i)]
                rows = float(lab.cells) if str(lab.cells).strip() not in ('', 'NA') else math.nan
                task = focus.get(lab.agreed, '')
            st = State(frozenset({q['cubeName']}), atoms, grouping, rows=rows)
            raw.steps.append(RawStep(st, times.get(int(q['original_id']), math.nan), task=task))
        if raw.steps:
            out.append(raw)
    return out


def dopan_goals(path) -> pd.DataFrame:
    """One row per exploration: cube, goal title, analyst comment, expertise grades and focus score."""
    root = _root(path, DOPAN)
    lab = root / 'data' / 'labels' / 'dopan'
    grades = {r['Exploration'].removesuffix('.log'): r for r in _semicolon_csv(lab / 'sessionFocusLabels.csv')} \
        if (lab / 'sessionFocusLabels.csv').exists() else {}
    skill = {r['Exploration'].removesuffix('.log'): r for r in _semicolon_csv(lab / 'skillScorePerExploration.csv')} \
        if (lab / 'skillScorePerExploration.csv').exists() else {}
    meta = {}
    for f in glob.glob(str(root / 'data' / 'logs' / 'dopan' / 'json' / '*.json')):
        d = json.loads(Path(f).read_text(encoding='utf-8'))
        first = min(int(q['id']) for q in d['queries']) if d['queries'] else None
        meta[first] = d
    rows = []
    for f in sorted(glob.glob(str(root / DOPAN / '*.json'))):
        d = json.loads(Path(f).read_text(encoding='utf-8'))
        sid = Path(f).name.removesuffix('.log.json')
        first = min(int(q['original_id']) for q in d['queries']) if d['queries'] else None
        m = meta.get(first, {})
        g, s = grades.get(sid, {}), skill.get(sid, {})
        score = s.get('Focus', '').replace(',', '.')
        rows.append(dict(dataset='dopan', session=sid, user=str(d['user']), goal=m.get('title') or '',
                         cube=m.get('cube') or '', comment=m.get('comment') or '',
                         expertise_abcd=g.get('Expertise ABCD', ''), expertise_abc=g.get('Expertise ABC', ''),
                         skill_expertise=s.get('Expertise', ''),
                         focus_score=float(score) if score else math.nan))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ IPUMS

IPUMS = 'data/logs/ipums'
IPUMS_FILTER = re.compile(r'([A-Za-z_]+)\.([A-Za-z_]+)="([^"]*)"')


def _ipums_blocks(path: Path):
    """(header dict, [(measures, levels, filters)]) per session in one file."""
    text = path.read_text(encoding='utf-8', errors='replace').replace('\r\n', '\n')
    for blk in text.split('#endSession'):
        lines = [x.rstrip() for x in blk.strip().split('\n')]
        if not any(x.startswith('#') for x in lines):
            continue
        head, queries, i = {}, [], 0
        while i < len(lines):
            x = lines[i]
            if re.fullmatch(r'#\d+', x):
                body = lines[i + 1:i + 4] + ['', '', '']
                queries.append((body[0], body[1], body[2]))
                i += 4
                continue
            if ':' in x:
                k, v = x.split(':', 1)
                head[k.strip()] = v.strip()
            i += 1
        yield head, queries


def _ipums_sessions(path):
    root = _root(path, IPUMS)
    for f in sorted(glob.glob(str(root / IPUMS / '*' / '*.txt'))):
        p = Path(f)
        parts = p.stem.split('_')
        user = f'{p.parent.name}/{"_".join(parts[:2])}'
        base = f'{p.parent.name}/{"_".join(parts[:3])}'
        for k, (head, queries) in enumerate(_ipums_blocks(p)):
            yield f'{base}#{k}', user, p.parent.name, head, queries


def read_ipums(path) -> list[RawSession]:
    out = []
    for sid, user, _, head, queries in _ipums_sessions(path):
        m = re.search(r'(\d+)', head.get('Representative Query', ''))
        rep = int(m.group(1)) - 1 if m else None  # 1-based in the log
        raw = RawSession('ipums', sid, user)
        for i, (_, levels, filters) in enumerate(queries):
            grouping = tuple(sorted(lv for lv in (x.strip() for x in levels.split(','))
                                    if lv and not lv.split('.')[-1].startswith('ALL')))
            atoms = _member_atoms((f'{d}.{lv}', v) for d, lv, v in IPUMS_FILTER.findall(filters))
            st = State(frozenset({'ipums'}), atoms, grouping)
            raw.steps.append(RawStep(st, math.nan, task='representative' if i == rep else ''))
        if raw.steps:
            out.append(raw)
    return out


def ipums_goals(path) -> pd.DataFrame:
    """One row per session: course, question id, representative query (0-based step), design time."""
    rows = []
    for sid, user, course, head, queries in _ipums_sessions(path):
        m = re.search(r'(\d+)', head.get('Representative Query', ''))
        t = re.search(r'(\d+)', head.get('Time for designing the session', ''))
        rows.append(dict(dataset='ipums', session=sid, user=user, goal=f"question {head.get('ID question', '')}",
                         course=course, question_id=head.get('ID question', ''),
                         representative_step=int(m.group(1)) - 1 if m else -1,
                         representative_query=json.dumps(queries[int(m.group(1)) - 1]) if m
                         and 0 < int(m.group(1)) <= len(queries) else '',
                         design_ms=float(t.group(1)) if t else math.nan,
                         n_click_reco=head.get('NbClickReco', ''), n_click_summary=head.get('NbClickSummary', '')))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Tableau

TABLEAU = 'code/master_file.csv'
TABLEAU_VIEW = {'tabdoc:pane-zoom-factor', 'tabdoc:pane-pan', 'tabdoc:zoom-level', 'tabdoc:pane-zoom-pan',
                'tabdoc:pane-zoom', 'tabui:show-quickfilter'}


def _quick_filter_values(qf: dict) -> list[str]:
    for p in qf.get('params', []):
        if 'domainTables' in p:
            return sorted(str(x.get('label')) for x in p['domainTables'] if x.get('isSelected'))
    return []


def _tableau_rows(root: Path) -> pd.DataFrame:
    csv.field_size_limit(sys.maxsize)
    d = pd.read_csv(root / TABLEAU, sep='|', dtype=str, keep_default_na=False, engine='python')
    d['seq'] = d.seqId.astype(int)
    return d.sort_values(['dataset', 'userid', 'task', 'seq'], kind='stable')


def read_tableau(path) -> list[RawSession]:
    root = _root(path, TABLEAU)
    d = _tableau_rows(root)
    out = []
    for (ds, uid, task), g in d.groupby(['dataset', 'userid', 'task'], sort=True):
        raw = RawSession('tableau', f'{ds}/{uid}/{task}', f'{ds}/{uid}')
        version: dict[tuple, int] = {}  # (sheet, field) -> edits of a filter logged without values
        last_filters: dict[str, set] = {}
        for r in g.itertuples(index=False):
            dm = json.loads(r.dataManipulation or '[]')
            enc = json.loads(r.encodings or '[]')
            measures = {x['colName'] for x in dm if x['type'] == 'aggregation'}
            parts = {x['colName']: x.get('func') for x in dm if x['type'] == 'group' and x.get('func') != 'case'}
            bins = {x['colName'] for x in dm if x['type'] == 'bin'}
            shelf = {x['colName'] for x in enc if x.get('colName') and x.get('encodingType')}
            grouping = tuple(sorted(f'bin({c})' if c in bins else f'{parts[c]}({c})' if c in parts else c
                                    for c in shelf - measures))
            filters = {x['colName']: x.get('quickFilter') for x in dm if x['type'] == 'filter'}
            sheet = r.sheet
            prev = last_filters.get(sheet, set())
            kind = ''
            if r.interactionType == 'worksheet-add':
                kind = 'restart'
            elif r.interactionType == 'worksheet-duplicate' or r.interactionTypeRaw in TABLEAU_VIEW:
                kind = 'view'
            elif r.interactionType == 'analysis-filter' and not set(filters) - prev:
                for c, qf in filters.items():  # an edit of an existing filter whose values are not logged
                    if not qf:
                        version[(sheet, c)] = version.get((sheet, c), 0) + 1
            last_filters[sheet] = set(filters)
            atoms = set()
            for c, qf in filters.items():
                values = _quick_filter_values(qf) if qf else []
                if values:
                    atoms.add(Atom(c, 'in' if len(values) > 1 else 'eq', ','.join(values)))
                else:
                    atoms.add(Atom(c, 'filter', f'v{version.get((sheet, c), 0)}'))
            st = State(frozenset({f'{ds}:{sheet}'}), frozenset(atoms), grouping)
            raw.steps.append(RawStep(st, pd.Timestamp(r.timestamp).timestamp(), task=task, action=kind))
        out.append(raw)
    return out


def tableau_goals(path) -> pd.DataFrame:
    """One row per task session: task, the answer type given with its text and grading, the goal attribute sets."""
    root = _root(path, TABLEAU)
    code = root / 'code'
    answers = pd.read_csv(code / 'task_answers.csv', dtype=str, keep_default_na=False)
    types = pd.read_csv(code / 'answer_types.csv', sep='|', dtype=str, keep_default_na=False)
    tmap = {(r.dataset, r.task, r.answerType): r for r in types.itertuples(index=False)}
    amap = {(r.dataset, r.task, r.userid): r for r in answers.itertuples(index=False)}
    prompt = json.loads((code / 'prompt_states.json').read_text(encoding='utf-8'))
    timing = pd.read_csv(code / 'user_task_subtask_info_withtiming.csv', dtype=str, keep_default_na=False)
    dur = {(r.dataset, r.task, r.userid): float(r.trimmedTaskDuration) for r in timing.itertuples(index=False)}
    keys = _tableau_rows(root)[['dataset', 'userid', 'task']].drop_duplicates()
    rows = []
    for ds, uid, task in keys.itertuples(index=False):
        a = amap.get((ds, task, uid))
        t = tmap.get((ds, task, a.answerType)) if a is not None else None
        sets = prompt.get(ds, {}).get(task, {})
        rows.append(dict(dataset='tableau', session=f'{ds}/{uid}/{task}', user=f'{ds}/{uid}', goal=f'{ds} {task}',
                         source_dataset=ds, task=task, open_ended=task == 't4',
                         finished=(a.finishedTask == 'True') if a is not None else None,
                         answer_type=a.answerType if a is not None else '',
                         answer=t.answer if t is not None else '',
                         answer_correct=(t.answerCorrect == 'True') if t is not None else None,
                         answer_thoroughness=t.answerThoroughness if t is not None else '',
                         goal_attribute_sets=json.dumps(sets, sort_keys=True),
                         duration_s=dur.get((ds, task, uid), math.nan)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ outputs

SOURCES = {
    'dopan': dict(source='github.com/Blobfish-LIFAT/IM-OLAP-Sessions @ e86085e0',
                  licence='none stated (no licence file; GitHub reports no licence)',
                  replay='no: the INSEE fact data is not in the repository; result cell counts are logged',
                  goal='free-text title per exploration (French), expertise grades, per-query focus labels'),
    'ipums': dict(source='github.com/Blobfish-LIFAT/IM-OLAP-Sessions @ e86085e0',
                  licence='none stated (no licence file; GitHub reports no licence)',
                  replay='no: IPUMS microdata needs registration, and the cube build is not included',
                  goal='question id (texts not included) and the representative query'),
    'tableau': dict(source='github.com/leibatt/characterizing-eva-tableau @ 9e22602d',
                    licence='none stated (no licence file; GitHub reports no licence)',
                    replay='no: the datasets are not in the repository, and most filters are logged without values',
                    goal='task id, graded answer, goal attribute sets per task'),
}

READERS = {'dopan': (read_dopan, dopan_goals), 'ipums': (read_ipums, ipums_goals),
           'tableau': (read_tableau, tableau_goals)}


def load(name: str, path) -> tuple[list[RawSession], pd.DataFrame]:
    """Wiring helper: sessions and goals of one source."""
    read, goals = READERS[name]
    return read(path), goals(path)


def summarise(steps: pd.DataFrame, sessions: list[RawSession]) -> dict:
    s = steps[steps.action != 'stop']
    lengths = s.groupby('session').size()
    final_atoms = [len(next((x.state.atoms for x in reversed(r.steps) if x.state.atoms), frozenset()))
                   for r in sessions]
    channels = {c: round(float((steps.loc[steps.action != 'stop', c] != '').mean()), 3) for c in CHANNELS}
    return dict(sessions=int(s.session.nunique()), steps=int(len(s)),
                length_median=float(lengths.median()), length_p90=float(lengths.quantile(0.9)),
                length_min=int(lengths.min()), length_max=int(lengths.max()),
                final_predicates_median=float(np.median(final_atoms)),
                final_predicates_p90=float(np.quantile(final_atoms, 0.9)),
                sessions_with_predicates=round(float(np.mean([a > 0 for a in final_atoms])), 3),
                action_mix={k: round(float(v), 3) for k, v in s.action.value_counts(normalize=True).items()},
                annotation_coverage=channels,
                task_labels={k: int(v) for k, v in s.task.value_counts().items() if k},
                **({'length_by_task': {t: dict(median=float(x.median()), p90=float(x.quantile(0.9)))
                                       for t, x in s.groupby(['task', 'session']).size().groupby(level=0)}}
                   if s.groupby('session').task.nunique().eq(1).all() and (s.task != '').all() else {}))


def describe_state(st: State) -> str:
    atoms = '; '.join(f'{a.field} {a.op} {a.term[:60]}' for a in sorted(st.atoms, key=lambda a: a.field))
    return f"tables={sorted(st.tables)} | atoms=[{atoms}] | grouping={list(st.grouping)}"


def examples(loaded: dict, steps: pd.DataFrame, goals: dict, k: int = 8) -> str:
    """One example session (its first `k` steps; user ids replaced) and its goal per source."""
    out = ['# Example sessions and goals', '',
           'One session per source: the shortest session with at least 5 steps and a predicate, cut to its '
           f'first {k} steps. User ids are replaced.', '']
    for name, sessions in loaded.items():
        pool = [s for s in sessions if len(s.steps) >= 5 and any(x.state.atoms for x in s.steps)]
        s = min(pool, key=lambda s: (len(s.steps), s.session)) if pool else max(sessions, key=lambda s: len(s.steps))
        a = steps[(steps.dataset == s.dataset) & (steps.session == s.session)].set_index('step')
        out += [f'## {name} ({len(s.steps)} steps, first {min(k, len(s.steps))} shown, user `user-A`)', '',
                '| step | action | size | sel | gap | progress | task | state |', '|---|---|---|---|---|---|---|---|']
        for i, st in enumerate(s.steps[:k]):
            r = a.loc[i]
            out.append(f'| {i} | {r.action} | {r["size"]} | {r.sel} | {r.gap} | {r.progress} | {r.task} | '
                       f'{describe_state(st.state).replace("|", "/")} |')
        g = goals[name]
        row = g[g.session == s.session].iloc[0].to_dict()
        row['user'] = 'user-A'
        row['session'] = '(above)'
        out += ['', 'Goal:', '', '```json', json.dumps(row, ensure_ascii=False, indent=1, default=str), '```', '']
    return '\n'.join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path, required=True)
    for name in READERS:
        ap.add_argument(f'--{name}', type=Path)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.output.exists():
        print(f'{args.output} exists; refusing to overwrite', file=sys.stderr)
        return 1
    frames, goals, summary, loaded = [], [], {}, {}
    for name in READERS:
        path = getattr(args, name)
        if path is None:
            continue
        sessions, g = load(name, path)
        steps = annotate(sessions)
        frames.append(steps)
        goals.append(g)
        summary[name] = {**SOURCES[name], **summarise(steps, sessions)}
        loaded[name] = sessions
        logger.info('%s: %d sessions, %d steps', name, len(sessions), len(steps))
    args.output.mkdir(parents=True)
    steps = pd.concat(frames, ignore_index=True)
    steps.to_parquet(args.output / 'steps.parquet', index=False)
    pd.crosstab(steps.dataset, steps.action, normalize='index').round(3).to_csv(args.output / 'action_mix.csv')
    g = pd.concat(goals, ignore_index=True)
    common = ['dataset', 'session', 'user', 'goal']
    pd.DataFrame({**{c: g[c] for c in common},
                  'meta': [json.dumps({k: v for k, v in r.items() if k not in common and not
                                       (isinstance(v, float) and math.isnan(v))}, ensure_ascii=False, default=str)
                           for r in g.to_dict('records')]}).to_parquet(args.output / 'goals.parquet', index=False)
    (args.output / 'goals.json').write_text(json.dumps(
        {name: x.astype(object).where(x.notna(), None).to_dict('records') for name, x in zip(loaded, goals)},
        ensure_ascii=False, indent=1, default=str))
    if args.dopan is not None:
        dopan_query_labels(args.dopan).to_parquet(args.output / 'dopan_query_labels.parquet', index=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    (args.output / 'examples.md').write_text(examples(loaded, steps, dict(zip(loaded, goals))))
    print(json.dumps(summary, indent=1, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
