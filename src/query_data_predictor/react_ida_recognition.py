"""Goal recognition on REACT-IDA sessions (the real-log test of the TPC-DS result).

Uses the dataset-agnostic recogniser in recognition_core. Each REACT action
becomes an event applied to the display it was taken from (so going back is a
free reset, not a scored move). Sort and project actions, and filters with an
empty result, are skipped as independent of the goal.

Candidate goals at a prefix:
- refinements of the last five distinct displays the analyst saw (and of the
  full table): the eight most interesting single additions by in-context
  interestingness, and for displays with at most one filter, two-step additions
  (5 x 5);
- the 20 most interesting single predicates over the whole table (history-free);
- for `goal_recog_crowd` only, other analysts' endpoints on the same capture.

beta is fitted by maximum likelihood with leave-one-user-out: the beta used for
a session comes from the other analysts' moves toward their own hindsight
endpoints. `goal_recog_beta387` uses the earlier full-data estimate instead.

    python -m query_data_predictor.react_ida_recognition --output artifacts/react-ida-recognition-v1
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from . import react_ida_gonogo as g
from .recognition_core import Event, Recogniser, Space, fit_beta

logger = logging.getLogger(__name__)
BETA_FULL = 3.87
_BETAS: dict[int, float] = {}
_ENDPOINTS: dict[bytes, tuple] = {}
_SPACES: dict[int, Space] = {}


def _key(mask: np.ndarray) -> bytes:
    return hashlib.blake2b(np.packbits(mask).tobytes(), digest_size=16).digest()


def _norm(atoms) -> tuple:
    by_field = {}
    for a in atoms:
        by_field[a.field] = a
    return tuple(sorted(by_field.values(), key=lambda a: (a.field, a.op, a.term)))


def events(steps: list[g.Step]) -> list[Event]:
    out = []
    for s in steps:
        if s.action_type not in ('filter', 'group'):
            continue
        if s.action_type == 'filter' and not s.mask.any():
            continue
        out.append(Event(_norm(s.parent_filters), s.parent_grouping[-1] if s.parent_grouping else None,
                         s.action_type, _norm(s.filters), s.grouping[-1] if s.grouping else None))
    return out


def space(project: g.Project) -> Space:
    if project.id not in _SPACES:
        _SPACES[project.id] = Space.from_atoms(project.vocabulary)
    return _SPACES[project.id]


def candidate_goals(ctx: g.Context, crowd: bool, with_quality: bool = False):
    """Candidate goals. With with_quality, also each goal's data evidence: the interestingness of its
    last added predicate in its parent context (for global atoms, in the whole table). Other
    analysts' endpoints get the pool's geometric-mean evidence."""
    p = ctx.project
    goals: dict[tuple, float | None] = {}

    def add(atoms, q=None):
        d = _norm(atoms)
        if d:
            goals.setdefault(d, q)

    def top(base: tuple, k: int) -> list:
        w = p.interest(p.mask(base))
        fixed = {a.field for a in base}
        order = np.argsort(-w, kind='stable')
        return [(p.vocabulary[i], float(w[i])) for i in order
                if w[i] > 0 and p.vocabulary[i].field not in fixed][:k]

    states = [()]
    for s in reversed(ctx.history):
        for st in (_norm(s.filters), _norm(s.parent_filters)):
            if st not in states:
                states.append(st)
    for st in states[:6]:
        for a, w in top(st, 8):
            add(st + (a,), w)
        if len(st) <= 1:
            for a, _ in top(st, 5):
                for b, w in top(st + (a,), 5):
                    add(st + (a, b), w)
    if crowd:
        for m, _ in ctx.crowd:
            atoms = _ENDPOINTS.get(_key(m))
            if atoms:
                add(atoms)
    full = p.interest(np.ones(p.n, dtype=bool))
    for i in np.argsort(-full, kind='stable')[:20]:
        if full[i] > 0:
            add((p.vocabulary[i],), float(full[i]))
    items = list(goals.items())[:500]
    if not with_quality:
        return [d for d, _ in items]
    known = [q for _, q in items if q]
    neutral = float(np.exp(np.mean(np.log(known)))) if known else 1.0
    return [d for d, _ in items], np.array([q if q else neutral for _, q in items])


GAMMA = 2.0  # weight of the data-evidence prior, as on TPC-DS


def _recognise(ctx: g.Context, k: int, beta: float, crowd: bool, gamma: float = 0.0) -> list[g.Candidate]:
    goals, quality = candidate_goals(ctx, crowd, with_quality=True)
    if not goals:
        return []
    post = Recogniser(space(ctx.project), beta).posterior(goals, events(ctx.history))
    if gamma:  # data-evidence prior: P(goal) proportional to quality^gamma
        post = post * np.maximum(quality, 1e-6) ** gamma
        post = post / post.sum()
    order = np.argsort(-post, kind='stable')[:k]
    return [g.Candidate(' AND '.join(a.text() for a in goals[i]), ctx.project.mask(goals[i]), float(post[i]))
            for i in order]


def m_goal_recog(ctx: g.Context, k: int) -> list[g.Candidate]:
    return _recognise(ctx, k, _BETAS.get(ctx.user_id, BETA_FULL), crowd=False)


def m_goal_recog_crowd(ctx: g.Context, k: int) -> list[g.Candidate]:
    return _recognise(ctx, k, _BETAS.get(ctx.user_id, BETA_FULL), crowd=True)


def m_goal_recog_beta387(ctx: g.Context, k: int) -> list[g.Candidate]:
    return _recognise(ctx, k, BETA_FULL, crowd=False)


def m_goal_recog_prior(ctx: g.Context, k: int) -> list[g.Candidate]:
    return _recognise(ctx, k, _BETAS.get(ctx.user_id, BETA_FULL), crowd=False, gamma=GAMMA)


def m_goal_recog_crowd_prior(ctx: g.Context, k: int) -> list[g.Candidate]:
    return _recognise(ctx, k, _BETAS.get(ctx.user_id, BETA_FULL), crowd=True, gamma=GAMMA)


NEW_METHODS = {'goal_recog': m_goal_recog, 'goal_recog_crowd': m_goal_recog_crowd,
               'goal_recog_beta387': m_goal_recog_beta387, 'goal_recog_prior': m_goal_recog_prior,
               'goal_recog_crowd_prior': m_goal_recog_crowd_prior}


def prepare(projects: dict[int, g.Project], sessions: list[g.Session],
            labels: dict[int, g.Label | None] | None = None, folds: int | None = None) -> dict[int, float]:
    """Register the methods, index endpoints by row set, and fit leave-one-user-out betas.

    `labels` overrides the hindsight endpoints, as in `g.evaluate`. With `folds`,
    users are grouped by `user_id mod folds` and each group's beta is fitted on
    the other groups (for logs with thousands of users, where one fit per user
    is quadratic)."""
    g.METHODS.update(NEW_METHODS)
    for name in NEW_METHODS:
        if name not in g.TRAJECTORY_METHODS:
            g.TRAJECTORY_METHODS.append(name)
    pairs = []
    for s in sessions:
        lab = labels[s.session_id] if labels is not None else g.label(s, projects[s.project_id].n)
        if lab is None:
            continue
        _ENDPOINTS[_key(lab.mask)] = _norm(lab.filters)
        pairs.append((s.user_id, events(s.steps), _norm(lab.filters), s.project_id))
    spaces = {p: space(proj) for p, proj in projects.items()}
    _BETAS.clear()
    group = (lambda u: u % folds) if folds else (lambda u: u)
    fitted: dict[int, float] = {}
    for u in sorted({u for u, *_ in pairs}):
        if group(u) not in fitted:
            train = [(ev, goal, pid) for uu, ev, goal, pid in pairs if group(uu) != group(u) and ev]
            fitted[group(u)] = fit_beta(train, lambda pid: spaces[pid])
        _BETAS[u] = fitted[group(u)]
    return dict(_BETAS)


def rules(points: pd.DataFrame) -> list[str]:
    """Pre-registered comparisons (search-paper/react-ida-recognition-prereg.md)."""
    lines = []
    for pop_name, pop in (('solved', points.solved), ('all', pd.Series(True, index=points.index))):
        for slice_name, sl in (('1 step', points.steps_before == 1), ('>=2 steps', points.steps_before >= 2)):
            sub = points[pop & sl & (points.observed >= 1)]
            per = sub.pivot_table(index='session_id', columns='method', values='hitk', aggfunc='mean')
            for ref in ('crowd', 'insight_global'):
                for m in ('goal_recog', 'goal_recog_crowd'):
                    if m not in per or ref not in per:
                        continue
                    d = (per[m] - per[ref]).dropna()
                    p = float(wilcoxon(d[d != 0]).pvalue) if (d != 0).sum() > 0 else 1.0
                    lines.append(f'{pop_name}, {slice_name}: {m} {per[m].mean():.2f} vs {ref} {per[ref].mean():.2f} '
                                 f'(gap {d.mean():+.2f}, p={p:.3g}, n={len(d)})')
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, default=Path('data/react_ida'))
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--top-k', type=int, default=g.TOP_K)
    ap.add_argument('--sessions', type=int, nargs='*')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if args.output.exists():
        print(f'{args.output} exists; output directories are never overwritten', file=sys.stderr)
        return 1
    projects, sessions = g.load(args.data)
    betas = prepare(projects, sessions)
    if args.sessions:
        sessions = [s for s in sessions if s.session_id in set(args.sessions)]
    methods = [m for m in g.METHODS if m != 'llm']
    labels, points = g.evaluate(projects, sessions, methods, args.top_k)
    table, lines = g.summarise(labels, points, methods)
    args.output.mkdir(parents=True)
    labels.to_csv(args.output / 'labels.csv', index=False)
    points.to_csv(args.output / 'points.csv', index=False)
    table.to_csv(args.output / 'summary.csv', index=False)
    rule_lines = rules(points)
    (args.output / 'config.json').write_text(json.dumps(dict(
        methods=methods, top_k=args.top_k, betas_leave_user_out={str(k): v for k, v in betas.items()},
        beta_full=BETA_FULL), indent=1))
    sections = ['# REACT-IDA goal recognition', '',
                f'Leave-one-user-out beta: median {np.median(list(betas.values())):.2f}, '
                f'range {min(betas.values()):.2f}-{max(betas.values()):.2f}', '',
                'Pre-registered comparisons (hit@5):', ''] + [f'- {l}' for l in rule_lines] + ['', 'Go/no-go rules:', '']
    sections += [f'- {l}' for l in lines] + ['']
    for population in table.population.unique():
        sub = table[table.population == population]
        show = sub.pivot_table(index='method', columns='slice', values='hitk')
        n = sub.groupby('slice').sessions.max().to_dict()
        show.columns = [f'{c} (n={n[c]})' for c in show.columns]
        sections += [f'hit@{args.top_k}, {population} sessions:', '', g._markdown(show), '']
    (args.output / 'summary.md').write_text('\n'.join(sections) + '\n')
    print('\n'.join(sections))
    return 0


if __name__ == '__main__':
    sys.exit(main())
