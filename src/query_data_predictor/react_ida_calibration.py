"""Calibrate the TPC-DS trajectory simulator on REACT-IDA.

For each REACT-IDA session with a filtered endpoint (react_ida_gonogo.label),
every filter or group action is scored under the simulator's Boltzmann model:
P(action) proportional to exp(-beta * change in distance to the endpoint), over
the same kinds of alternatives (add or change a filter from the capture's
vocabulary, group by an attribute). Moves back to an earlier display and filters
with an empty result are counted as noise rates instead. beta is fitted by
maximum likelihood, with a bootstrap interval over users.

The endpoint is a hindsight label, so beta-hat describes how directly analysts
moved toward where they stopped, not toward what they wanted.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .react_ida_gonogo import KEYS, Atom, _atom, jaccard, label, load


def _distance(state: frozenset, grouping: str | None, target: frozenset) -> float:
    target_fields = {a.field for a in target}
    d = 0.0
    for t in target:
        if t not in state:
            d += 0.5 if grouping == t.field and not any(a.field == t.field for a in state) else 1.0
    d += len(state - target)
    del target_fields
    return d


def collect(data_dir: Path) -> tuple[list[dict], dict]:
    projects, sessions = load(data_dir)
    actions = pd.read_csv(data_dir / 'session_repositories' / 'actions.tsv', sep='\t', escapechar='\\',
                          keep_default_na=False)
    displays = pd.read_csv(data_dir / 'session_repositories' / 'displays.tsv', sep='\t', escapechar='\\',
                           keep_default_na=False).set_index('display_id')

    def filters(display_id) -> frozenset:
        return frozenset(a for a in (_atom(f) for f in json.loads(displays.loc[display_id, 'filtering'])['list'])
                         if a is not None)

    def grouping(display_id) -> str | None:
        g = json.loads(displays.loc[display_id, 'grouping'])['list']
        return g[-1]['field'] if g else None

    events, counts = [], defaultdict(int)
    for s in sessions:
        project = projects[s.project_id]
        lab = label(s, project.n)
        rows = actions[actions.session_id == s.session_id].sort_values('action_id')
        prev_child = None
        for _, r in rows.iterrows():
            counts['actions'] += 1
            back = prev_child is not None and r.parent_display_id != prev_child
            prev_child = r.child_display_id
            counts['back'] += back
            after = filters(r.child_display_id)
            empty = bool(after) and not project.mask(tuple(after)).any()
            if r.action_type == 'filter':
                counts['filters'] += 1
                counts['typo'] += empty
            if lab is None or empty or r.action_type not in ('filter', 'group'):
                continue
            before = filters(r.parent_display_id)
            target = frozenset(lab.filters)
            g_before = grouping(r.parent_display_id)
            # Alternatives: add or change a filter using the vocabulary, or group by an attribute.
            alts = []
            for a in project.vocabulary:
                same = [b for b in before if b.field == a.field]
                alts.append((frozenset(before - set(same)) | {a}, None))
            for f in KEYS:
                if f != g_before:
                    alts.append((before, f))
            if r.action_type == 'filter':
                obs = (after, None)
            else:
                obs = (before, json.loads(r.action_params).get('field'))
            if obs not in alts:
                alts.append(obs)
            d0 = _distance(before, g_before, target)
            deltas = np.array([_distance(st, g, target) - d0 for st, g in alts])
            events.append(dict(user=s.user_id, session=s.session_id, solved=s.solved,
                               deltas=deltas, observed=alts.index(obs)))
    return events, counts


def neg_loglik(beta: float, events: list[dict]) -> float:
    total = 0.0
    for e in events:
        logits = -beta * e['deltas']
        m = logits.max()
        total += logits[e['observed']] - (m + math.log(np.exp(logits - m).sum()))
    return -total


def fit(events: list[dict]) -> float:
    return float(minimize_scalar(lambda b: neg_loglik(b, events), bounds=(0, 30), method='bounded').x)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, default=Path('data/react_ida'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--bootstrap', type=int, default=200)
    args = ap.parse_args(argv)
    if args.output.exists():
        print(f'{args.output} exists; output directories are never overwritten', file=sys.stderr)
        return 1
    events, counts = collect(args.data)
    out = {'events': len(events), 'sessions': len({e['session'] for e in events}),
           'p_back': counts['back'] / counts['actions'], 'p_typo_per_filter': counts['typo'] / counts['filters'],
           'counts': dict(counts)}
    for name, sub in (('all', events), ('solved', [e for e in events if e['solved']])):
        beta = fit(sub)
        users = sorted({e['user'] for e in sub})
        by_user = defaultdict(list)
        for e in sub:
            by_user[e['user']].append(e)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(args.bootstrap):
            pick = rng.choice(users, size=len(users), replace=True)
            boots.append(fit([e for u in pick for e in by_user[u]]))
        improving = float(np.mean([e['deltas'][e['observed']] < 0 for e in sub]))
        out[name] = {'beta_hat': beta, 'ci95': [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                     'events': len(sub), 'improving_share': improving,
                     'mean_alternatives': float(np.mean([len(e['deltas']) for e in sub]))}
    args.output.mkdir(parents=True)
    (args.output / 'calibration.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
