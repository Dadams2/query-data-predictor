"""Go/no-go check for destination inference on real analyst sessions (REACT-IDA).

REACT-IDA (Milo & Somech, KDD 2018) logs 56 cyber-security analysts exploring
four Honeynet packet captures with filter, group, sort and project actions.
Each session is marked as having solved its capture's challenge or not.

A session's destination is taken in hindsight: the rows of the last filtered
display it reached. Arrival is the first action whose display covers those
rows with Jaccard >= ARRIVAL_JACCARD. For every prefix before arrival, each
method sees only the actions so far and the table, and returns up to K
candidate descriptions. Each description is scored by the Jaccard of its rows
with the destination. Methods never see the destination, the arrival step, or
later actions.

The question is whether anything recovers the destination before the analyst
gets there, and if so whether a simple query-aware heuristic already does.
Labels are hindsight endpoints, not ground-truth interest.

Data: scripts/download_react_ida.sh.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import re
import shlex
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

logger = logging.getLogger(__name__)

KEYS = ['eth_dst', 'eth_src', 'highest_layer', 'info_line', 'ip_dst', 'ip_src',
        'length', 'number', 'sniff_timestamp', 'tcp_dstport', 'tcp_srcport', 'tcp_stream']
# Columns used to profile a set of rows when scoring how much a filter changes it.
PROFILE = ['highest_layer', 'ip_src', 'ip_dst', 'eth_src', 'eth_dst',
           'tcp_srcport', 'tcp_dstport', 'length']
CONDITIONS = {8: 'eq', 32: 'gt', 64: 'ge', 128: 'lt', 256: 'le', 512: 'ne',
              16: 'contains', 2: 'startswith', 4: 'endswith'}
ARRIVAL_JACCARD = 0.9
HIT_JACCARD = 0.5
TOP_K = 5
# Methods that read the trajectory, as opposed to the table or other users' logs.
TRAJECTORY_METHODS = ['insight_context', 'predicate_relax', 'attention_belief', 'implicit_labels', 'llm']
REFERENCE_METHODS = ['current', 'crowd', 'insight_global']


# ---------------------------------------------------------------- data model

@dataclass(frozen=True)
class Atom:
    field: str
    op: str
    term: str

    def text(self) -> str:
        return f'{self.field} {self.op} {self.term!r}'


@dataclass
class Step:
    action_type: str
    field: str | None
    filters: tuple[Atom, ...]
    grouping: tuple[str, ...]
    mask: np.ndarray
    # The display the action was applied to. It differs from the previous step's
    # display when the analyst went back first.
    parent_filters: tuple[Atom, ...] = ()
    parent_grouping: tuple[str, ...] = ()
    back: bool = False


@dataclass
class Session:
    session_id: int
    user_id: int
    project_id: int
    solved: bool
    steps: list[Step]


@dataclass
class Candidate:
    description: str
    mask: np.ndarray
    score: float = 0.0


@dataclass
class Label:
    mask: np.ndarray
    filters: tuple[Atom, ...]
    arrival: int  # index of the first action whose display reaches the destination


class Project:
    """One capture table, with atom masks and profile encodings cached."""

    def __init__(self, project_id: int, df: pd.DataFrame):
        self.id = project_id
        self.df = df.reset_index(drop=True)
        self.n = len(self.df)
        self._masks: dict[Atom, np.ndarray] = {}
        self._str = {c: self.df[c].astype(str).str.lower() for c in KEYS if self.df[c].dtype == object}
        self.profile = self._encode_profile()
        self.vocabulary = self._build_vocabulary()
        self.vocab_matrix = np.stack([self.mask_atom(a) for a in self.vocabulary]).astype(np.float32)
        self._interest_cache: dict[bytes, np.ndarray] = {}

    def mask_atom(self, atom: Atom) -> np.ndarray:
        if atom in self._masks:
            return self._masks[atom]
        col = self.df[atom.field]
        term = atom.term
        if atom.op in ('contains', 'startswith', 'endswith'):
            s = self._str.get(atom.field)
            if s is None:
                s = col.astype(str).str.lower()
            t = term.strip('*').lower()
            fn = {'contains': lambda: s.str.contains(t, regex=False),
                  'startswith': lambda: s.str.startswith(t),
                  'endswith': lambda: s.str.endswith(t)}[atom.op]
            m = fn().fillna(False).to_numpy(dtype=bool)
        else:
            op = {'eq': np.equal, 'ne': np.not_equal, 'gt': np.greater, 'ge': np.greater_equal,
                  'lt': np.less, 'le': np.less_equal}[atom.op]
            try:
                value = float(term)
                values = pd.to_numeric(col, errors='coerce').to_numpy(dtype=float)
                if col.dtype == object and atom.op in ('eq', 'ne'):
                    raise ValueError  # compare identifiers as text
            except ValueError:
                value = term
                values = col.astype(str).to_numpy()
            with np.errstate(invalid='ignore'):
                m = np.asarray(op(values, value), dtype=bool)
            if atom.op != 'ne':
                m &= col.notna().to_numpy()
        self._masks[atom] = m
        return m

    def mask(self, atoms) -> np.ndarray:
        m = np.ones(self.n, dtype=bool)
        for a in atoms:
            m = m & self.mask_atom(a)
        return m

    def _encode_profile(self) -> list[np.ndarray]:
        """One-hot (rows x values) per profile column, top 30 values plus other and null."""
        out = []
        for c in PROFILE:
            s = self.df[c]
            top = s.value_counts().index[:30]
            codes = np.full(self.n, len(top), dtype=np.int64)
            for i, v in enumerate(top):
                codes[(s == v).to_numpy()] = i
            codes[s.isna().to_numpy()] = len(top) + 1
            onehot = np.zeros((self.n, len(top) + 2), dtype=np.float32)
            onehot[np.arange(self.n), codes] = 1
            out.append(onehot)
        return out

    def _build_vocabulary(self) -> list[Atom]:
        """Data-derived single-attribute predicates, deduplicated by extension."""
        atoms: list[Atom] = []
        for c in KEYS:
            s = self.df[c]
            if c == 'info_line':
                counts = Counter()
                for line in s.dropna().astype(str):
                    toks = set(t.strip() for t in re.findall(r'\[([^\]]+)\]', line))
                    toks |= {w.lower() for w in re.findall(r'[A-Za-z][A-Za-z0-9._/-]{2,}', line)}
                    counts.update(toks)
                for tok, k in counts.most_common(300):
                    if k >= 2:
                        atoms.append(Atom(c, 'contains', tok))
            elif c == 'sniff_timestamp':
                minutes = s.dropna().astype(str).str[:16].value_counts()
                atoms += [Atom(c, 'startswith', v) for v in minutes.index[:50]]
            elif s.dtype == object:
                vc = s.value_counts()
                atoms += [Atom(c, 'eq', v) for v, k in vc.items() if k >= 2][:200]
                atoms += [Atom(c, 'ne', v) for v in vc.index[:10]]
            else:
                vc = s.value_counts()
                atoms += [Atom(c, 'eq', _num(v)) for v, k in vc.items() if k >= 2][:100]
                for q in np.unique(s.dropna().quantile(np.linspace(0.1, 0.9, 9)).to_numpy()):
                    atoms += [Atom(c, 'ge', _num(q)), Atom(c, 'lt', _num(q))]
        seen, out = set(), []
        for a in atoms:
            m = self.mask_atom(a)
            k = int(m.sum())
            if k == 0 or k == self.n:
                continue
            h = hashlib.blake2b(np.packbits(m).tobytes(), digest_size=12).digest()
            if h not in seen:
                seen.add(h)
                out.append(a)
        return out

    def interest(self, context: np.ndarray) -> np.ndarray:
        """Per vocabulary atom: how much (context AND atom) differs from context.

        Mean total-variation distance over the profile columns, times
        sqrt(support), and zero when the atom leaves the context unchanged or
        empty. History-free, in the spirit of ATENA's interestingness reward.
        """
        key = hashlib.blake2b(np.packbits(context).tobytes(), digest_size=16).digest()
        if key in self._interest_cache:
            return self._interest_cache[key]
        ctx = context.astype(np.float32)
        sub = self.vocab_matrix * ctx  # atoms x rows
        size = sub.sum(1)
        csize = ctx.sum()
        tvd = np.zeros(len(self.vocabulary), dtype=np.float32)
        for onehot in self.profile:
            p_ctx = ctx @ onehot / max(csize, 1)
            p_sub = (sub @ onehot) / np.maximum(size, 1)[:, None]
            tvd += 0.5 * np.abs(p_sub - p_ctx).sum(1)
        tvd /= len(self.profile)
        support = size / max(csize, 1)
        score = tvd * np.sqrt(support)
        score[(size == 0) | (size >= csize)] = 0
        self._interest_cache[key] = score
        return score


def _num(v) -> str:
    v = float(v)
    return str(int(v)) if v.is_integer() else repr(v)


def jaccard(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


# ------------------------------------------------------------------ loading

def load(data_dir: Path) -> tuple[dict[int, Project], list[Session]]:
    projects = {}
    for p in (1, 2, 3, 4):
        df = pd.read_csv(data_dir / 'raw_datasets' / f'{p}.tsv', sep='\t', index_col=0)
        projects[p] = Project(p, df)
    actions = pd.read_csv(data_dir / 'session_repositories' / 'actions.tsv', sep='\t',
                          escapechar='\\', keep_default_na=False)
    displays = pd.read_csv(data_dir / 'session_repositories' / 'displays.tsv', sep='\t',
                           escapechar='\\', keep_default_na=False).set_index('display_id')
    sessions = []
    for sid, g in actions.sort_values('action_id').groupby('session_id', sort=True):
        project = projects[int(g.project_id.iloc[0])]
        steps = []
        prev_child = None

        def display_state(display_id):
            disp = displays.loc[display_id]
            filters = tuple(_atom(f) for f in json.loads(disp.filtering)['list'])
            filters = tuple(dict.fromkeys(a for a in filters if a is not None))
            grouping = tuple(gr['field'] for gr in json.loads(disp.grouping)['list'])
            return filters, grouping

        for _, row in g.iterrows():
            params = json.loads(row.action_params) if row.action_params else {}
            filters, grouping = display_state(row.child_display_id)
            if row.parent_display_id in displays.index:
                parent_filters, parent_grouping = display_state(row.parent_display_id)
            else:  # a few parents are missing from the log: assume the previous display
                parent_filters, parent_grouping = (steps[-1].filters, steps[-1].grouping) if steps else ((), ())
            fld = params.get('field')
            back = prev_child is not None and row.parent_display_id != prev_child
            prev_child = row.child_display_id
            steps.append(Step(row.action_type, fld if fld in KEYS else None, filters, grouping,
                              project.mask(filters), parent_filters, parent_grouping, back))
        sessions.append(Session(int(sid), int(g.user_id.iloc[0]), project.id,
                                str(g.solution.iloc[0]) == 'True', steps))
    return projects, sessions


def _atom(f: dict) -> Atom | None:
    op = CONDITIONS.get(f.get('condition'))
    if op is None or f.get('field') not in KEYS:
        return None
    return Atom(f['field'], op, str(f.get('term', '')))


def label(session: Session, n: int) -> Label | None:
    """Rows of the last non-trivial filtered display, and when the session first reached them."""
    target = None
    for step in reversed(session.steps):
        k = int(step.mask.sum())
        if step.filters and 0 < k < n:
            target = step
            break
    if target is None:
        return None
    arrival = next(i for i, s in enumerate(session.steps) if jaccard(s.mask, target.mask) >= ARRIVAL_JACCARD)
    return Label(target.mask, target.filters, arrival)


# ------------------------------------------------------------------ methods

@dataclass
class Context:
    project: Project
    history: list[Step]
    crowd: list[tuple[np.ndarray, str]]  # other users' endpoints on this project
    rng: np.random.Generator
    llm: 'LLMProposer | None' = None
    user_id: int | None = None  # for per-user fitting (e.g. leave-user-out beta); never a label

    @property
    def current(self) -> np.ndarray:
        return self.history[-1].mask if self.history else np.ones(self.project.n, dtype=bool)

    @property
    def current_filters(self) -> tuple[Atom, ...]:
        return self.history[-1].filters if self.history else ()


def _refinements(ctx: Context, weights: np.ndarray, k: int) -> list[Candidate]:
    order = np.argsort(-weights, kind='stable')
    out = []
    for i in order:
        if weights[i] <= 0 or len(out) >= k:
            break
        a = ctx.project.vocabulary[i]
        out.append(Candidate(' AND '.join(x.text() for x in ctx.current_filters + (a,)),
                             ctx.current & ctx.project.mask_atom(a), float(weights[i])))
    return out


def m_random(ctx: Context, k: int) -> list[Candidate]:
    w = np.zeros(len(ctx.project.vocabulary))
    w[ctx.rng.choice(len(w), size=min(k, len(w)), replace=False)] = 1
    return _refinements(ctx, w, k)


def m_current(ctx: Context, k: int) -> list[Candidate]:
    return [Candidate(' AND '.join(a.text() for a in ctx.current_filters) or 'all rows', ctx.current)]


def m_crowd(ctx: Context, k: int) -> list[Candidate]:
    clusters: list[list] = []  # [mask, description, count]
    for m, desc in ctx.crowd:
        for c in clusters:
            if jaccard(c[0], m) >= ARRIVAL_JACCARD:
                c[2] += 1
                break
        else:
            clusters.append([m, desc, 1])
    clusters.sort(key=lambda c: -c[2])
    return [Candidate(d, m, float(n)) for m, d, n in clusters[:k]]


def m_insight_global(ctx: Context, k: int) -> list[Candidate]:
    full = np.ones(ctx.project.n, dtype=bool)
    w = ctx.project.interest(full)
    order = np.argsort(-w, kind='stable')[:k]
    return [Candidate(ctx.project.vocabulary[i].text(), ctx.project.mask_atom(ctx.project.vocabulary[i]), float(w[i]))
            for i in order if w[i] > 0]


def m_insight_context(ctx: Context, k: int) -> list[Candidate]:
    return _refinements(ctx, ctx.project.interest(ctx.current), k)


def _attended_fields(history: list[Step], decay: float, window: int | None) -> dict[str, float]:
    att: dict[str, float] = defaultdict(float)
    recent = history[-window:] if window else history
    for age, step in enumerate(reversed(recent)):
        w = decay ** age
        if step.field:
            att[step.field] += w
        for g in step.grouping:
            att[g] += 0.5 * w
    return att


def m_predicate_relax(ctx: Context, k: int) -> list[Candidate]:
    """Refine on recently touched attributes, or drop one of the current filters."""
    att = _attended_fields(ctx.history, decay=0.6, window=3)
    interest = ctx.project.interest(ctx.current)
    rank = np.argsort(np.argsort(-interest, kind='stable'), kind='stable')
    salience = 1 - rank / max(len(rank), 1)
    fields = np.array([a.field for a in ctx.project.vocabulary])
    w = np.array([att.get(f, 0.0) for f in fields]) * (0.5 + salience) * (interest > 0)
    cands = _refinements(ctx, w, k)
    filters = ctx.current_filters
    for i in range(len(filters)):
        rest = filters[:i] + filters[i + 1:]
        cands.append(Candidate(' AND '.join(a.text() for a in rest) or 'all rows', ctx.project.mask(rest), 0.3))
    if filters:
        cands.append(Candidate(' AND '.join(a.text() for a in filters), ctx.current, 0.2))
    return _dedupe(sorted(cands, key=lambda c: -c.score), k)


def m_attention_belief(ctx: Context, k: int) -> list[Candidate]:
    """P(attribute | whole history), smoothed, times in-context interest of the refinement."""
    att = _attended_fields(ctx.history, decay=0.8, window=None)
    fields = sorted({a.field for a in ctx.project.vocabulary})
    prior = np.array([0.5 + att.get(f, 0.0) for f in fields])
    p = dict(zip(fields, prior / prior.sum()))
    w = np.array([p[a.field] for a in ctx.project.vocabulary]) * ctx.project.interest(ctx.current)
    return _refinements(ctx, w, k)


def m_implicit_labels(ctx: Context, k: int) -> list[Candidate]:
    """Explore-by-example with the trajectory as labels.

    Rows the analyst kept by the latest filter are positives; rows that filter
    removed from its parent display are negatives. A depth-3 tree over the
    vocabulary atoms generalises them to the whole table, and its positive
    leaves become candidate descriptions.
    """
    from sklearn.tree import DecisionTreeClassifier

    last_filter = next((i for i in range(len(ctx.history) - 1, -1, -1)
                        if ctx.history[i].action_type == 'filter'), None)
    if last_filter is None:
        return m_insight_context(ctx, k)
    pos = ctx.history[last_filter].mask
    parent = ctx.history[last_filter - 1].mask if last_filter > 0 else np.ones(ctx.project.n, dtype=bool)
    neg = parent & ~pos
    if not pos.any() or not neg.any():
        return m_insight_context(ctx, k)
    X = ctx.project.vocab_matrix.T  # rows x atoms
    idx = np.flatnonzero(pos | neg)
    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(X[idx], pos[idx])
    leaves = tree.apply(X)
    t = tree.tree_
    cands = []
    for leaf in np.unique(leaves):
        value = t.value[leaf][0]
        classes = list(tree.classes_)
        if True not in classes:
            continue
        purity = value[classes.index(True)] / value.sum()
        if purity < 0.5:
            continue
        m = leaves == leaf
        cands.append(Candidate(f'tree leaf {leaf}', m, float(purity * np.sqrt(m.sum()))))
    predicted = tree.predict(X).astype(bool)
    if predicted.any():
        cands.insert(0, Candidate('tree positive region', predicted, float('inf')))
    return _dedupe(sorted(cands, key=lambda c: -c.score), k)


def m_llm(ctx: Context, k: int) -> list[Candidate]:
    if ctx.llm is None:
        return []
    out = []
    for atoms in ctx.llm.propose(ctx, k):
        out.append(Candidate(' AND '.join(a.text() for a in atoms) or 'all rows', ctx.project.mask(atoms)))
    return _dedupe(out, k)


def _dedupe(cands: list[Candidate], k: int) -> list[Candidate]:
    out, seen = [], set()
    for c in cands:
        h = hashlib.blake2b(np.packbits(c.mask).tobytes(), digest_size=12).digest()
        if h in seen or not c.mask.any():
            continue
        seen.add(h)
        out.append(c)
        if len(out) == k:
            break
    return out


METHODS = {
    'random': m_random,
    'current': m_current,
    'crowd': m_crowd,
    'insight_global': m_insight_global,
    'insight_context': m_insight_context,
    'predicate_relax': m_predicate_relax,
    'attention_belief': m_attention_belief,
    'implicit_labels': m_implicit_labels,
    'llm': m_llm,
}


class LLMProposer:
    """Asks an external command (e.g. `claude -p`) for candidate filters; caches replies on disk."""

    def __init__(self, command: str, cache_dir: Path):
        self.command = shlex.split(command)
        self.cache_dir = cache_dir
        cache_dir.mkdir(parents=True, exist_ok=True)

    def prompt(self, ctx: Context, k: int) -> str:
        df = ctx.project.df
        schema = []
        for c in KEYS:
            top = df[c].astype(str).value_counts().index[:8].tolist()
            schema.append(f'- {c}: e.g. {top}')
        log = []
        for i, s in enumerate(ctx.history):
            filt = ' AND '.join(a.text() for a in s.filters) or 'none'
            grp = ', '.join(s.grouping) or 'none'
            log.append(f'{i + 1}. {s.action_type} {s.field or ""} -> display: filters [{filt}], '
                       f'group by [{grp}], {int(s.mask.sum())} rows')
        return (
            'An analyst is exploring a table of network packets to uncover a security event.\n'
            f'The table has {ctx.project.n} rows. Columns and common values:\n' + '\n'.join(schema) +
            '\n\nTheir actions so far (each shows the display it produced):\n' +
            ('\n'.join(log) if log else '(none yet)') +
            f'\n\nPredict up to {k} sets of rows the analyst is heading toward, most likely first. '
            'Each is a conjunction of filters. Allowed ops: eq, ne, gt, ge, lt, le, contains, startswith. '
            'contains is a case-insensitive substring match. Reply with JSON only, in the form '
            '[[{"field": "...", "op": "...", "term": "..."}], ...].'
        )

    def propose(self, ctx: Context, k: int) -> list[tuple[Atom, ...]]:
        text = self.prompt(ctx, k)
        key = hashlib.sha256((' '.join(self.command) + '\n' + text).encode()).hexdigest()
        path = self.cache_dir / f'{key}.json'
        if path.exists():
            reply = json.loads(path.read_text())['reply']
        else:
            res = subprocess.run(self.command, input=text, capture_output=True, text=True, timeout=300)
            reply = res.stdout
            path.write_text(json.dumps({'prompt': text, 'reply': reply, 'returncode': res.returncode}))
        return _parse_llm(reply)


def _parse_llm(reply: str) -> list[tuple[Atom, ...]]:
    match = re.search(r'\[.*\]', reply, re.S)
    if not match:
        return []
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return []
    out = []
    for conj in data if isinstance(data, list) else []:
        conj = conj if isinstance(conj, list) else [conj]
        atoms = tuple(Atom(f['field'], f['op'], str(f['term'])) for f in conj
                      if isinstance(f, dict) and f.get('field') in KEYS
                      and f.get('op') in CONDITIONS.values() and 'term' in f)
        if atoms:
            out.append(atoms)
    return out


# --------------------------------------------------------------- evaluation

def oracle(project: Project, target: np.ndarray) -> float:
    """Best Jaccard reachable by one vocabulary atom or a conjunction of two."""
    inter = project.vocab_matrix @ target.astype(np.float32)
    sizes = project.vocab_matrix.sum(1)
    j = inter / (sizes + target.sum() - inter)
    best = float(j.max())
    top = np.argsort(-j)[:30]
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            m = project.mask_atom(project.vocabulary[top[a]]) & project.mask_atom(project.vocabulary[top[b]])
            best = max(best, jaccard(m, target))
    return best


def evaluate(projects: dict[int, Project], sessions: list[Session], methods: list[str], k: int,
             llm: LLMProposer | None = None, labels: dict[int, Label | None] | None = None,
             crowd_key=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score each method at every prefix up to arrival.

    `labels` overrides the hindsight destination (the last filtered display) with
    one given by the log, such as a gold answer. `crowd_key(session)` says whose
    endpoints form a session's crowd (default: sessions on the same project); the
    masks must then share a row space.
    """
    if labels is None:
        labels = {s.session_id: label(s, projects[s.project_id].n) for s in sessions}
    if crowd_key is None:
        crowd_key = lambda s: s.project_id  # noqa: E731
    endpoints = defaultdict(list)  # crowd key -> (user, mask, description)
    for s in sessions:
        lab = labels[s.session_id]
        if lab is not None:
            endpoints[crowd_key(s)].append((s.user_id, lab.mask, ' AND '.join(a.text() for a in lab.filters)))

    label_rows, point_rows = [], []
    for s in sessions:
        project = projects[s.project_id]
        lab = labels[s.session_id]
        label_rows.append(dict(
            session_id=s.session_id, user_id=s.user_id, project_id=s.project_id, solved=s.solved,
            n_actions=len(s.steps), labelled=lab is not None,
            n_filters=len(lab.filters) if lab else 0,
            support=float(lab.mask.mean()) if lab else np.nan,
            arrival=lab.arrival if lab else np.nan,
            destination=' AND '.join(a.text() for a in lab.filters) if lab else '',
            oracle=oracle(project, lab.mask) if lab else np.nan,
        ))
        if lab is None:
            continue
        crowd = [(m, d) for u, m, d in endpoints[crowd_key(s)] if u != s.user_id]
        for L in range(lab.arrival + 1):
            ctx = Context(project, s.steps[:L], crowd,
                          np.random.default_rng([s.session_id, L]), llm, s.user_id)
            for name in methods:
                cands = METHODS[name](ctx, k)[:k]
                js = [jaccard(c.mask, lab.mask) for c in cands]
                point_rows.append(dict(
                    session_id=s.session_id, user_id=s.user_id, project_id=s.project_id, solved=s.solved,
                    method=name, observed=L, steps_before=lab.arrival + 1 - L,
                    fraction=L / lab.arrival if lab.arrival else np.nan,
                    n_candidates=len(cands),
                    j1=js[0] if js else 0.0, jk=max(js) if js else 0.0,
                    top1=cands[0].description if cands else '',
                ))
    points = pd.DataFrame(point_rows)
    points['hit1'] = points.j1 >= HIT_JACCARD
    points['hitk'] = points.jk >= HIT_JACCARD
    return pd.DataFrame(label_rows), points


def _cluster_bootstrap(df: pd.DataFrame, col: str, reps: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean of session-level values, resampling users."""
    by_user = df.groupby('user_id')[col].apply(list)
    if len(by_user) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    users = by_user.index.to_numpy()
    stats = []
    for _ in range(reps):
        pick = rng.choice(users, size=len(users), replace=True)
        vals = [v for u in pick for v in by_user[u]]
        stats.append(np.mean(vals))
    return tuple(np.percentile(stats, [2.5, 97.5]))


def summarise(labels: pd.DataFrame, points: pd.DataFrame, methods: list[str]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    slices = {
        'no_history (observed=0)': points.observed == 0,
        '1 step before arrival': (points.steps_before == 1) & (points.observed >= 1),
        '2 steps before arrival': (points.steps_before == 2) & (points.observed >= 1),
        '3+ steps before arrival': (points.steps_before >= 3) & (points.observed >= 1),
        'fraction <= 0.5': (points.fraction <= 0.5) & (points.observed >= 1),
    }
    populations = {'solved': points.solved, 'all': pd.Series(True, index=points.index)}
    if 'crowd' in methods:
        # Destinations other users' endpoints do not already cover: where a trajectory has to help.
        c0 = points[(points.method == 'crowd') & (points.observed == 0)]
        missed = set(c0.loc[~c0.hitk, 'session_id'])
        populations['solved, crowd misses'] = points.solved & points.session_id.isin(missed)
    for population, pop_mask in populations.items():
        for slice_name, smask in slices.items():
            sub = points[pop_mask & smask]
            for m in methods:
                per_session = sub[sub.method == m].groupby(['session_id', 'user_id'])[['hitk', 'hit1', 'jk', 'j1']].mean().reset_index()
                if per_session.empty:
                    continue
                lo, hi = _cluster_bootstrap(per_session, 'hitk')
                rows.append(dict(population=population, slice=slice_name, method=m,
                                 sessions=len(per_session), users=per_session.user_id.nunique(),
                                 hitk=per_session.hitk.mean(), hitk_lo=lo, hitk_hi=hi,
                                 hit1=per_session.hit1.mean(), jk=per_session.jk.mean(), j1=per_session.j1.mean()))
    table = pd.DataFrame(rows)
    return table, verdict(labels, points, table, methods)


def verdict(labels: pd.DataFrame, points: pd.DataFrame, table: pd.DataFrame, methods: list[str]) -> list[str]:
    """Apply the decision rules fixed before the first run (see module docstring of the notes)."""
    lines = []
    lab = labels[labels.labelled & labels.solved]
    feasible = (lab.oracle >= HIT_JACCARD).mean() if len(lab) else np.nan
    lines.append(f'Feasibility: {feasible:.0%} of {len(lab)} labelled solved sessions have a destination '
                 f'the vocabulary can express (oracle Jaccard >= {HIT_JACCARD}); rule needs >= 80%.')
    primary = table[(table.population == 'solved') & (table.slice == '1 step before arrival')].set_index('method')
    if primary.empty:
        lines.append('No solved session has history before arrival; nothing to decide.')
        return lines
    refs = [m for m in REFERENCE_METHODS if m in primary.index]
    traj = [m for m in TRAJECTORY_METHODS if m in primary.index and primary.loc[m, 'sessions'] > 0]
    if not refs or not traj:
        return lines
    best_ref = max(refs, key=lambda m: primary.loc[m, 'hitk'])
    best_traj = max(traj, key=lambda m: primary.loc[m, 'hitk'])
    gap = primary.loc[best_traj, 'hitk'] - primary.loc[best_ref, 'hitk']
    p = _paired_p(points, best_traj, best_ref)
    lines.append(f'Signal: best trajectory method {best_traj} hit@K {primary.loc[best_traj, "hitk"]:.2f} vs best '
                 f'reference {best_ref} {primary.loc[best_ref, "hitk"]:.2f} (gap {gap:+.2f}, Wilcoxon p={p:.3g}); '
                 'rule needs gap >= 0.10 and p < .05.')
    if 'predicate_relax' in primary.index:
        richer = [m for m in ('attention_belief', 'implicit_labels', 'llm') if m in traj]
        if richer:
            best_rich = max(richer, key=lambda m: primary.loc[m, 'hitk'])
            g2 = primary.loc[best_rich, 'hitk'] - primary.loc['predicate_relax', 'hitk']
            lines.append(f'Headroom over the heuristic: {best_rich} minus predicate_relax = {g2:+.2f}; '
                         'rule needs >= 0.05 to justify search machinery.')
    signal = gap >= 0.10 and p < 0.05
    if not (feasible >= 0.8):
        lines.append('Verdict: the destination vocabulary is wrong for these sessions; fix it before reading the rest.')
    elif not signal:
        lines.append('Verdict: NO-GO on the predictability premise for these sessions.')
    elif 'predicate_relax' in primary.index and best_traj == 'predicate_relax':
        lines.append('Verdict: signal exists but the simple heuristic is best; contribution is benchmark/framing, not search.')
    else:
        lines.append('Verdict: GO.')
    return lines


def _paired_p(points: pd.DataFrame, a: str, b: str) -> float:
    sub = points[points.solved & (points.steps_before == 1) & (points.observed >= 1)]
    per = sub.pivot_table(index='session_id', columns='method', values='hitk', aggfunc='mean')
    if a not in per or b not in per:
        return np.nan
    d = (per[a] - per[b]).dropna()
    if (d != 0).sum() == 0:
        return 1.0
    return float(wilcoxon(d[d != 0]).pvalue)


# ---------------------------------------------------------------------- cli

def _markdown(df: pd.DataFrame) -> str:
    cols = [df.index.name or ''] + [str(c) for c in df.columns]
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for idx, row in df.iterrows():
        lines.append('| ' + ' | '.join([str(idx)] + ['' if pd.isna(v) else f'{v:.2f}' for v in row]) + ' |')
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', type=Path, default=Path('data/react_ida'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--methods', nargs='+', default=[m for m in METHODS if m != 'llm'], choices=list(METHODS))
    parser.add_argument('--top-k', type=int, default=TOP_K)
    parser.add_argument('--llm-cmd', help='command that reads a prompt on stdin, e.g. "claude -p --model claude-sonnet-5-5"')
    parser.add_argument('--sessions', type=int, nargs='*', help='restrict to these session ids (debugging)')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')

    if args.output.exists():
        print(f'{args.output} exists; output directories are never overwritten', file=sys.stderr)
        return 1
    if 'llm' in args.methods and not args.llm_cmd:
        parser.error('--methods llm needs --llm-cmd')

    projects, sessions = load(args.data)
    if args.sessions:
        sessions = [s for s in sessions if s.session_id in set(args.sessions)]
    llm = LLMProposer(args.llm_cmd, args.data / 'llm_cache') if args.llm_cmd else None
    labels, points = evaluate(projects, sessions, args.methods, args.top_k, llm)
    table, lines = summarise(labels, points, args.methods)

    args.output.mkdir(parents=True)
    labels.to_csv(args.output / 'labels.csv', index=False)
    points.to_csv(args.output / 'points.csv', index=False)
    table.to_csv(args.output / 'summary.csv', index=False)
    (args.output / 'config.json').write_text(json.dumps(dict(
        methods=args.methods, top_k=args.top_k, llm_cmd=args.llm_cmd,
        arrival_jaccard=ARRIVAL_JACCARD, hit_jaccard=HIT_JACCARD,
        vocabulary_sizes={p: len(pr.vocabulary) for p, pr in projects.items()}), indent=2))
    lab = labels[labels.labelled]
    desc = [
        f'Sessions: {len(labels)} ({labels.solved.sum()} solved); with a filtered destination: '
        f'{len(lab)} ({lab.solved.sum()} solved).',
        f'Destination filters: {lab.n_filters.value_counts().sort_index().to_dict()}; '
        f'median support {lab.support.median():.3f}; arrival step median {lab.arrival.median():.0f} '
        f'(arrival at the first action: {(lab.arrival == 0).mean():.0%}).',
    ]
    sections = []
    for population in table.population.unique():
        sub = table[table.population == population]
        show = sub.pivot_table(index='method', columns='slice', values='hitk')
        n = sub.groupby('slice').sessions.max().to_dict()
        show.columns = [f'{c} (n={n[c]})' for c in show.columns]
        sections += [f'hit@{args.top_k} (Jaccard >= {HIT_JACCARD}), {population} sessions, session-averaged:', '',
                     _markdown(show), '']
    report = '\n'.join(['# REACT-IDA go/no-go', '', *desc, '', *lines, '', *sections])
    (args.output / 'summary.md').write_text(report + '\n')
    print(report)
    return 0


if __name__ == '__main__':
    sys.exit(main())
