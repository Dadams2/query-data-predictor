"""Exploration logs from several sources in one action vocabulary.

Every log becomes a sequence of states per session. A state is the set of
tables (or the knowledge-graph anchor) a query reads, a set of predicates
(`Atom(field, op, term)`) and a grouping. Each step is then classified by how
its state differs from the previous one (a REACT-IDA action applied to an
earlier display is recorded as a backtrack to that display, then the action):

    start      first step of a session
    add        one new predicate on a new field
    drop       one predicate removed
    tune       numeric thresholds moved, nothing added or removed
    pivot      one categorical predicate changed to another value
    jump       two or more predicates added, removed or changed at once
    lookup     an add, pivot or jump whose new predicate pins an identifier
    group      grouping changed, predicates unchanged
    view       predicates and grouping unchanged (sort, projection, re-run)
    backtrack  returns to a state seen earlier in the session (not the last one)
    switch     back to a table read earlier in the session, with a new state
               (interleaved lines of inquiry)
    restart    a new table, or no field in common with the last state
    browse     schema exploration (SPARQL with a variable predicate, or an
               unfiltered read of a table not seen before in the session)
    collect    the analyst takes a result away (click-out, export, save,
               full text, a note or highlight); only search-interface logs
    stop       the session ended (appended after the last step)

and annotated with where it lands in the data, when the source allows:

    size       result rows: empty, one, small (2-100), medium (101-10k), large
    sel        selectivity change relative to the parent: narrower, same, wider
    gap        seconds since the previous step: <10, <60, <300, longer
    progress   change in distance to the session's last filtered state (its
               destination in hindsight): closer, same, farther
    unusual    how much the result's profile differs from the parent's (tertiles
               within the source; replayable sources only)

`progress` is a hindsight quantity: every session reaches its own last
filtered state, so what distinguishes sessions is how directly they got
there. Missing annotations are left empty ('').

Sources and what they support:

    react_ida  REACT-IDA (Milo & Somech 2018). Replayed against the capture
               tables: all annotations.
    sqlshare   Timestamped SQLShare sessions (`sqlshare_sessions`). Action, gap
               and progress only; most tables were not released.
    sdss       SkyServer sessions (`data/skyserver_sessions.csv.gz`). Result
               row counts are logged, so size and sel; no timestamps.
    esw        Exploratory Search Workflows (Lissandrini et al. 2025), SPARQL
               over Wikidata with logged results: size and sel; no gap.
    trivago    RecSys Challenge 2019 hotel search sessions: filter state per
               step and gap; size and sel by replaying the filters on the
               city's hotels (those ever shown for the city) and their
               properties. A sample of sessions.
    suss       Sowiport User Search Sessions 2016-17 (library search): query
               terms and facets per search, record views and exports, gap.
               A sample of sessions.
    rda        Research Data Australia 2019 portal log: query terms and
               facets per search, record views and data access, gap; size
               when the first page is not full.
    apd        Analytic Provenance Datasets, text (Mohseni et al. 2018):
               searches, document opens, notes; gap; each step carries the
               manually coded top-down or bottom-up label of its segment.
    dopan, ipums, tableau
               OLAP and Tableau analysis sessions (`logs_analysis`), with their
               goals in goals.parquet. IPUMS is flagged `fit_excluded` (no
               sizes or gaps, short sessions); `process_model` skips it.
    sparc, cosql, wikidata
               Multi-turn text-to-SQL sessions replayed on the Spider SQLite
               databases, and organic Wikidata SPARQL streaks
               (`logs_sparc_wikidata`). SParC and Wikidata have no user key, so
               each session is its own user (for the held-out split).

SPARQL (ESW, Wikidata) is read with `sparql_query_state`, which opens up
OPTIONAL, UNION and SERVICE blocks and protects literals and IRIs before
`sparql_state` reads the triples. exploration-logs-v1/v2 read ESW with
`sparql_state` alone (`--esw-parser v2`).

    python -m query_data_predictor.exploration_logs --output artifacts/<dir> \\
        --react-ida data/react_ida --sqlshare data/sqlshare/sessions-sdss30 ...
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import glob
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from .react_ida_gonogo import Atom

logger = logging.getLogger(__name__)

ACTIONS = ['start', 'add', 'drop', 'tune', 'pivot', 'jump', 'lookup', 'group', 'view',
           'backtrack', 'switch', 'restart', 'browse', 'collect', 'stop']
CHANNELS = {
    'size': ['empty', 'one', 'small', 'medium', 'large'],
    'sel': ['narrower', 'same', 'wider'],
    'gap': ['<10s', '<1m', '<5m', 'long'],
    'progress': ['closer', 'same', 'farther'],
    'unusual': ['low', 'mid', 'high'],
}
NUMERIC_OPS = {'lt', 'le', 'gt', 'ge', 'between'}
ID_FIELD = re.compile(r'(^|_|\b)(obj|spec|photo|plate|fiber|run|cgi|item|user|session)?_?id$|objid$|^id_|^key$', re.I)
LOOKUP_FUNCTIONS = re.compile(r'^fget(nearby|nearest|objfrom|objectsfrom|spec)', re.I)


@dataclass
class State:
    tables: frozenset = frozenset()
    atoms: frozenset = frozenset()
    grouping: tuple = ()
    browse: bool = False  # a schema-exploration query
    rows: float = math.nan  # result rows, if known
    profile: object = None  # replayable sources: the result's row mask, for `unusual`


@dataclass
class RawStep:
    state: State
    t: float = math.nan  # seconds since the epoch
    parent: int | None = None  # index of the state this step was applied to (default: the previous step)
    task: str = ''  # source-specific label (ESW task step, APD coded strategy)
    action: str = ''  # set by sources whose events say what the step was (item views, exports)


@dataclass
class RawSession:
    dataset: str
    session: str
    user: str
    steps: list[RawStep] = field(default_factory=list)
    truncated: bool = False  # cut at max_steps; no stop is appended


# ------------------------------------------------------------------ classification

def _fields(atoms) -> dict[str, set]:
    out: dict[str, set] = {}
    for a in atoms:
        out.setdefault(a.field, set()).add(a)
    return out


def _numeric(a: Atom) -> bool:
    if a.op in NUMERIC_OPS:
        return True
    try:
        float(a.term)
        return a.op not in ('eq', 'ne', 'in')
    except ValueError:
        return False


def _is_lookup(a: Atom) -> bool:
    if a.field.startswith('fn:') and LOOKUP_FUNCTIONS.match(a.field[3:]):
        return True
    if a.op in ('eq', 'in') and (ID_FIELD.search(a.field) or a.field == 'subject'):
        return True
    return a.op == 'eq' and re.fullmatch(r'\d{9,}', a.term or '') is not None


def classify(before: State, after: State, seen: list[State], prev: State) -> str:
    """The action that turned `before` into `after`; `seen` are the session's earlier states."""
    key = (after.tables, after.atoms, after.grouping)
    if any((s.tables, s.atoms, s.grouping) == key for s in seen) and key != (prev.tables, prev.atoms, prev.grouping) \
            and key != (before.tables, before.atoms, before.grouping):
        return 'backtrack'
    if after.browse:
        return 'browse'
    if after.tables and before.tables and not (after.tables & before.tables):
        earlier = any(s.tables & after.tables for s in seen)
        if not after.atoms and not earlier:
            return 'browse'
        return 'switch' if earlier else 'restart'
    fb, fa = _fields(before.atoms), _fields(after.atoms)
    added = [f for f in fa if f not in fb]
    dropped = [f for f in fb if f not in fa]
    changed = [f for f in fa if f in fb and fa[f] != fb[f]]
    n = len(added) + len(dropped) + len(changed)
    if n == 0:
        return 'group' if after.grouping != before.grouping else 'view'
    if before.atoms and after.atoms and not (set(fa) & set(fb)):
        return 'restart'
    new = after.atoms - before.atoms
    if any(_is_lookup(a) for a in new) and (added or changed):
        return 'lookup'
    if not added and not dropped and all(_numeric(a) for f in changed for a in fa[f] | fb[f]):
        return 'tune'  # thresholds moved, possibly several at once (a window moved)
    if n >= 2:
        return 'jump'
    return 'add' if added else 'drop' if dropped else 'pivot'


def distance(state: State, final: State) -> float:
    """Missing final predicates (half if the field is filtered differently), extra fields, table change."""
    fs = _fields(state.atoms)
    d = 0.0
    for a in final.atoms:
        if a not in state.atoms:
            d += 0.5 if a.field in fs else 1.0
    ff = {a.field for a in final.atoms}
    d += sum(1 for f in fs if f not in ff)
    if final.tables and state.tables != final.tables:
        d += 1.0
    return d


def _size_bin(rows: float) -> str:
    if math.isnan(rows):
        return ''
    if rows <= 0:
        return 'empty'
    if rows <= 1:
        return 'one'
    if rows <= 100:
        return 'small'
    if rows <= 10_000:
        return 'medium'
    return 'large'


def _gap_bin(gap: float) -> str:
    if math.isnan(gap) or gap < 0:
        return ''
    return '<10s' if gap < 10 else '<1m' if gap < 60 else '<5m' if gap < 300 else 'long'


def annotate(sessions: list[RawSession], unusual=None) -> pd.DataFrame:
    """One row per step (plus a stop row per complete session) with the action and annotations.

    unusual(parent_state, state) -> float, for replayable sources; binned into
    tertiles over the source.
    """
    rows = []
    for s in sessions:
        states = [st.state for st in s.steps]
        final = next((x for x in reversed(states) if x.atoms), states[-1])
        d_prev = None
        for i, st in enumerate(s.steps):
            p = (st.parent if st.parent is not None else i - 1)
            before = states[p] if p >= 0 else State()
            if i == 0:
                action = 'start'
            elif st.action:
                action = st.action
            else:
                action = classify(before, st.state, states[:i], states[i - 1])
            d = distance(st.state, final)
            progress = ''
            if d_prev is not None:
                progress = 'closer' if d < d_prev else 'farther' if d > d_prev else 'same'
            d_prev = d
            sel = ''
            r0, r1 = before.rows, st.state.rows
            if i > 0 and not (math.isnan(r0) or math.isnan(r1)):
                ratio = math.log((r1 + 1) / (r0 + 1))
                sel = 'narrower' if ratio < -0.1 else 'wider' if ratio > 0.1 else 'same'
            gap = s.steps[i].t - s.steps[i - 1].t if i > 0 else math.nan
            u = math.nan
            if unusual is not None and i > 0:
                u = unusual(before, st.state)
            rows.append(dict(dataset=s.dataset, session=s.session, user=s.user, step=i, action=action,
                             size=_size_bin(st.state.rows), sel=sel, gap=_gap_bin(gap), progress=progress,
                             unusual_value=u, rows=st.state.rows, gap_s=gap, distance=d,
                             n_atoms=len(st.state.atoms), task=st.task))
        if not s.truncated:
            rows.append(dict(dataset=s.dataset, session=s.session, user=s.user, step=len(s.steps),
                             action='stop', size='', sel='', gap='', progress='', unusual_value=math.nan,
                             rows=math.nan, gap_s=math.nan, distance=0.0, n_atoms=0, task=''))
    df = pd.DataFrame(rows)
    df['unusual'] = ''
    for ds, g in df.groupby('dataset'):
        v = g.unusual_value.dropna()
        if len(v) >= 30:
            lo, hi = v.quantile([1 / 3, 2 / 3])
            lab = np.where(g.unusual_value.isna(), '',
                           np.where(g.unusual_value <= lo, 'low', np.where(g.unusual_value <= hi, 'mid', 'high')))
            df.loc[g.index, 'unusual'] = lab
    return df


# ------------------------------------------------------------------ SQL

def _lit(e) -> str | None:
    from sqlglot import exp
    if isinstance(e, exp.Paren):
        return _lit(e.this)
    if isinstance(e, exp.Neg):
        v = _lit(e.this)
        return None if v is None else '-' + v
    if isinstance(e, exp.Literal):
        return e.this
    if isinstance(e, exp.Boolean):
        return str(e.this).lower()
    return None


def _col(e) -> str | None:
    from sqlglot import exp
    if isinstance(e, exp.Paren):
        return _col(e.this)
    if isinstance(e, exp.Column):
        return e.name.lower()
    return None


FLIP = {'lt': 'gt', 'le': 'ge', 'gt': 'lt', 'ge': 'le', 'eq': 'eq', 'ne': 'ne'}


def sql_state(sql: str, dialect: str = 'tsql') -> State | None:
    """A permissive reading of one SQL statement: every `column op literal` in its WHERE clauses
    (disjunctions flattened), BETWEEN as two bounds, IN as one set predicate, the tables it
    reads, table-valued functions as predicates, and its grouping. None if it does not parse."""
    import sqlglot  # only the SQL sources need it
    from sqlglot import exp
    ops = {exp.EQ: 'eq', exp.NEQ: 'ne', exp.LT: 'lt', exp.LTE: 'le', exp.GT: 'gt', exp.GTE: 'ge'}
    try:
        tree = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return None
    if tree is None:
        return None
    tables = frozenset(t.name.lower() for t in tree.find_all(exp.Table) if t.name)
    atoms = set()
    for w in tree.find_all(exp.Where):
        for c in w.find_all(*ops):
            col, lit, op = _col(c.this), _lit(c.expression), ops[type(c)]
            if col is None or lit is None:
                col, lit, op = _col(c.expression), _lit(c.this), FLIP[op]
            if col is not None and lit is not None:
                atoms.add(Atom(col, op, lit))
        for c in w.find_all(exp.Between):
            col, lo, hi = _col(c.this), _lit(c.args.get('low')), _lit(c.args.get('high'))
            if col is not None and lo is not None and hi is not None:
                atoms.add(Atom(col, 'between', f'{lo}..{hi}'))
        for c in w.find_all(exp.In):
            col = _col(c.this)
            vals = [_lit(v) for v in c.expressions]
            if col is not None and vals and None not in vals:
                atoms.add(Atom(col, 'in', ','.join(sorted(vals))))
        for c in w.find_all(exp.Like):
            col, lit = _col(c.this), _lit(c.expression)
            if col is not None and lit is not None:
                atoms.add(Atom(col, 'like', lit))
    for f in tree.find_all(exp.Anonymous):
        if LOOKUP_FUNCTIONS.match(f.name or ''):
            args = ','.join(a.sql() for a in f.expressions)
            atoms.add(Atom('fn:' + f.name.lower(), 'call', args))
    grouping = ()
    g = tree.find(exp.Group)
    if g is not None:
        grouping = tuple(c for c in (_col(e) for e in g.expressions) if c)
    return State(tables=tables, atoms=frozenset(atoms), grouping=grouping)


# ------------------------------------------------------------------ readers

def read_react_ida(data_dir: Path):
    """REACT-IDA sessions replayed on the capture tables; `unusual` is the profile TVD to the parent."""
    from . import react_ida_gonogo as g
    projects, sessions = g.load(Path(data_dir))
    actions = pd.read_csv(Path(data_dir) / 'session_repositories' / 'actions.tsv', sep='\t', escapechar='\\',
                          keep_default_na=False)
    times = dict(zip(actions.action_id, pd.to_datetime(actions.creation_time).astype('int64') / 1e9))
    order = actions.sort_values('action_id').groupby('session_id').action_id.apply(list).to_dict()
    out = []
    for s in sessions:
        proj = projects[s.project_id]
        table = frozenset({f'capture{s.project_id}'})
        root = State(table, frozenset(), (), rows=float(proj.n), profile=(proj, np.ones(proj.n, bool)))
        raw = RawSession('react_ida', str(s.session_id), str(s.user_id), [RawStep(root)])
        ids = order[s.session_id]
        index = {((), ()): 0}
        for k, st in enumerate(s.steps):
            state = State(table, frozenset(st.filters), tuple(st.grouping), rows=float(st.mask.sum()),
                          profile=(proj, st.mask))
            t = times.get(ids[k], math.nan)
            if st.back:  # the analyst went back to an earlier display first: record that as its own step
                parent = index.get((tuple(st.parent_filters), tuple(st.parent_grouping)))
                if parent is not None and parent != len(raw.steps) - 1:
                    raw.steps.append(RawStep(raw.steps[parent].state, t))
            raw.steps.append(RawStep(state, t))
            index[(tuple(st.filters), tuple(st.grouping))] = len(raw.steps) - 1
        raw.steps[0].t = raw.steps[1].t if len(raw.steps) > 1 else math.nan
        out.append(raw)

    def unusual(before: State, after: State) -> float:
        if before.profile is None or after.profile is None:
            return math.nan
        proj, m0 = before.profile
        _, m1 = after.profile
        n0, n1 = m0.sum(), m1.sum()
        if n0 == 0 or n1 == 0:
            return math.nan
        tvd = 0.0
        for onehot in proj.profile:
            p0 = m0.astype(np.float32) @ onehot / n0
            p1 = m1.astype(np.float32) @ onehot / n1
            tvd += 0.5 * np.abs(p1 - p0).sum()
        return float(tvd / len(proj.profile))
    return out, unusual


def read_sqlshare(sessions_dir: Path) -> list[RawSession]:
    d = pd.read_parquet(Path(sessions_dir) / 'statements.parquet').sort_values(['session_id', 'local_rank'])
    out = []
    for sid, g in d.groupby('session_id', sort=True):
        raw = RawSession('sqlshare', str(sid), str(g.user.iloc[0]))
        for sql, t in zip(g.statement, g.time_start):
            st = sql_state(sql)
            if st is None:
                continue
            raw.steps.append(RawStep(st, pd.Timestamp(t).timestamp()))
        if raw.steps:
            out.append(raw)
    return out


# SkyServer views over the same base tables: a switch between them is a change of object class.
SDSS_VIEWS = {'photoobj': {'photoobjall', 'photoobj', 'photoprimary', 'photosecondary', 'phototag', 'star',
                           'galaxy', 'unknown', 'sky', 'starTag'.lower(), 'galaxytag'},
              'specobj': {'specobjall', 'specobj', 'specphotoall', 'specphoto'}}
HEX_ID = re.compile(r"x'([0-9a-f]+)'(?:::bigint)?", re.I)


def _sdss_state(sql: str) -> State | None:
    st = sql_state(HEX_ID.sub(lambda m: str(int(m.group(1), 16)), sql))
    if st is None:
        return None
    tables, atoms = set(), set(st.atoms)
    for t in st.tables:
        base = next((b for b, views in SDSS_VIEWS.items() if t in views), t)
        tables.add(base)
        if base != t:
            atoms.add(Atom(f'{base}.view', 'eq', t))
    return State(frozenset(tables), frozenset(atoms), st.grouping)


def read_sdss(path: Path, max_steps: int = 200) -> list[RawSession]:
    """SkyServer sessions; long sessions are cut at max_steps (and marked truncated). Views of one
    base table (Star, Galaxy, PhotoPrimary, ...) are read as that table plus a predicate on the view."""
    d = pd.read_csv(path).sort_values(['session_id', 'query_position'])
    out = []
    for sid, g in d.groupby('session_id', sort=True):
        raw = RawSession('sdss', str(sid), str(sid), truncated=len(g) > max_steps)
        for sql, rows in zip(g.current_query.head(max_steps), g.result_row_count.head(max_steps)):
            st = _sdss_state(sql)
            if st is None:
                continue
            st.rows = float(rows) if pd.notna(rows) else math.nan
            st.browse = not st.atoms and not st.grouping and bool(re.search(r'\btop\s+\d+|\blimit\b', sql, re.I)) \
                and len(st.tables) == 1
            raw.steps.append(RawStep(st))
        if raw.steps:
            out.append(raw)
    return out


ENTITY = r'(?:wd:|<http://www\.wikidata\.org/entity/)([QP]\d+)>?'
PROP = r'(?:wdt:|wd:|p:|ps:|pq:|<http://www\.wikidata\.org/prop/(?:direct/)?)(P\d+)>?'


def sparql_state(q: str) -> State:
    """Predicates of one SPARQL query, by pattern: `?x P Q` gives (P eq Q), a constant subject gives
    (subject eq Q), FILTER comparisons give (P op value) for the property that binds the variable,
    VALUES gives a set predicate. A variable predicate (`Q ?p ?o`) marks schema exploration."""
    body = re.sub(r'#[^\n]*', ' ', q)
    m = re.search(r'\{(.*)\}', body, re.S)
    where = m.group(1) if m else body
    atoms = set()
    binds: dict[str, str] = {}
    browse = False
    for subj, pred, obj in re.findall(r'(\S+)\s+(\S+)\s+([^\s.;]+)\s*[.;}]?', where):
        if subj.upper() in ('FILTER', 'VALUES', 'OPTIONAL', 'BIND', 'SERVICE', 'MINUS') or subj.startswith('FILTER'):
            continue
        if pred.startswith('?'):
            browse = True
        pm = re.fullmatch(PROP, pred)
        if pm is None:
            continue
        p = pm.group(1)
        om = re.fullmatch(ENTITY, obj)
        sm = re.fullmatch(ENTITY, subj)
        if om:
            atoms.add(Atom(p, 'eq', om.group(1)))
        elif obj.startswith('?'):
            binds[obj] = p
        if sm:
            atoms.add(Atom('subject', 'eq', sm.group(1)))
    for sm in re.finditer(r'(?:^|[\s{.])' + ENTITY + r'\s+\?', where):
        atoms.add(Atom('subject', 'eq', sm.group(1)))
    for var, op, val in re.findall(r'FILTER\s*\(\s*(\?\w+)\s*(<=|>=|!=|=|<|>)\s*([^)\s]+)', where, re.I):
        atoms.add(Atom(binds.get(var, var), {'<': 'lt', '<=': 'le', '>': 'gt', '>=': 'ge', '=': 'eq', '!=': 'ne'}[op],
                       val.strip('"\'')))
    for var, pat in re.findall(r'FILTER\s*\(\s*(?:regex|contains)\s*\(\s*(?:str\()?\s*(\?\w+)\)?\s*,\s*"([^"]*)"', where, re.I):
        atoms.add(Atom(binds.get(var, var), 'contains', pat.lower()))
    for var, vals in re.findall(r'VALUES\s+(\?\w+)\s*\{([^}]*)\}', where, re.I):
        ids = sorted(re.findall(ENTITY, vals))
        if ids:
            atoms.add(Atom('subject' if var not in binds else binds[var], 'in', ','.join(ids)))
    grouping = ()
    gm = re.search(r'GROUP\s+BY\s+((?:\?\w+\s*)+)', body, re.I)
    if gm:
        grouping = tuple(binds.get(v, v) for v in gm.group(1).split())
    return State(tables=frozenset(), atoms=frozenset(atoms), grouping=grouping, browse=browse and not atoms - {
        a for a in atoms if a.field == 'subject'})


WD_IRI = [
    (re.compile(r'<http://www\.wikidata\.org/entity/([QPL]\d+)>'), r'wd:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/direct/(P\d+)>'), r'wdt:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/statement/(P\d+)>'), r'ps:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/qualifier/(P\d+)>'), r'pq:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/(P\d+)>'), r'p:\1'),
]


def compact_iris(q: str) -> str:
    """Wikidata IRIs in their usual prefixed forms (`wd:`, `wdt:`, `p:`, `ps:`, `pq:`), which `sparql_state` reads."""
    for pat, rep in WD_IRI:
        q = pat.sub(rep, q)
    return q


def _balanced(s: str, i: int, open_: str, close: str) -> int:
    """Index just past the bracket group starting at s[i] == open_."""
    depth = 0
    for j in range(i, len(s)):
        if s[j] == open_:
            depth += 1
        elif s[j] == close:
            depth -= 1
            if depth == 0:
                return j + 1
    return len(s)


SPARQL_TOKEN = re.compile(r'<[^>\s]*>|"(?:[^"\\]|\\.)*"(?:\^\^\S+|@[\w-]+)?|[?$]\w+'
                          r'|[{}()\[\];,]|\.(?!\d)|[^\s{}()\[\];,]+')
BLOCK_WORDS = {'OPTIONAL', 'MINUS', 'UNION', 'GRAPH', 'SILENT', 'SERVICE'}
SUBQUERY_WORDS = {'SELECT', 'DISTINCT', 'REDUCED', 'WHERE', 'LIMIT', 'OFFSET', 'ORDER', 'GROUP', 'BY', 'HAVING',
                  'ASC', 'DESC', 'AS'}


def flatten_sparql(q: str) -> str:
    """Rewrite a query so `sparql_state` reads it triple by triple: its WHERE body becomes one
    `s p o .` per triple pattern (OPTIONAL, UNION and SERVICE blocks opened up; `;` and `,`
    lists expanded; FILTER NOT EXISTS, BIND and blank-node lists dropped), followed by the
    VALUES and FILTER clauses (FILTERs without redundant parentheses or whitespace). Dots, semicolons, spaces and
    '#' inside IRIs and literals become underscores (the triple pattern stops at the first three;
    `sparql_state` drops '#' to the end of the line as a comment). Spaced property-path operators
    keep the path's first step."""
    m = re.search(r'\{(.*)\}', q, re.S)
    if m is None:
        return q
    head, body, tail = q[:m.start()], m.group(1), q[m.end():]
    extras, rest, i = [], [], 0
    kw = re.compile(r'\b(FILTER|BIND|VALUES)\b', re.I)
    while True:
        k = kw.search(body, i)
        if k is None:
            rest.append(body[i:])
            break
        rest.append(body[i:k.start()])
        word, j = k.group(1).upper(), k.end()
        if word == 'VALUES':
            b = body.find('{', j)
            end = _balanced(body, b, '{', '}') if b >= 0 else len(body)
            extras.append(body[k.start():end])
        else:
            nb = re.match(r'\s*(NOT\s+)?EXISTS\s*\{', body[j:], re.I)
            if nb:
                end = _balanced(body, j + nb.end() - 1, '{', '}')
            else:
                b = body.find('(', j)
                end = _balanced(body, b, '(', ')') if b >= 0 else len(body)
                if word == 'FILTER':
                    f = body[k.start():end]
                    for _ in range(5):
                        f = re.sub(r'\(\s*\((.*)\)\s*\)', r'(\1)', f, flags=re.S)
                    # no whitespace outside string literals, so no FILTER fragment reads as a triple
                    f = ''.join(p if p.startswith('"') else re.sub(r'\s+', '', p)
                                for p in re.split(r'("(?:[^"\\]|\\.)*")', f))
                    extras.append(f)
        i = end
    triples, terms, skip_iri, skip_step = [], [], False, False
    for tok in SPARQL_TOKEN.findall(''.join(rest)):
        up = tok.upper()
        if re.fullmatch(r'[*+?/|^]+', tok):
            skip_step = skip_step or '/' in tok or '|' in tok
            continue
        if skip_step:
            skip_step = False
            continue
        if skip_iri:
            skip_iri = False
            if tok.startswith('<') or ':' in tok:
                continue
        if tok in '()':
            continue
        if up in BLOCK_WORDS or up in SUBQUERY_WORDS or tok in '{}[]':
            terms = []
            skip_iri = up in ('SERVICE', 'GRAPH')
        elif tok == '.':
            terms = []
        elif tok == ';':
            terms = terms[:1]
        elif tok == ',':
            terms = terms[:2]
        else:
            if tok.startswith('<') or tok.startswith('"'):
                tok = re.sub(r'[\s.;#]', '_', tok)
            terms.append(tok)
            if len(terms) == 3:
                triples.append(' '.join(terms) + ' .')
                terms = terms[:2]
    return head + '{ ' + ' '.join(triples) + ' ' + ' '.join(extras) + ' }' + tail


def sparql_query_state(q: str) -> State:
    """`sparql_state` of a whole query as people write it: IRIs compacted, nested OPTIONAL, UNION
    and SERVICE blocks opened up, FILTERs and literals made safe (`flatten_sparql`). Used for ESW
    from exploration-logs-v3 on and for the Wikidata logs; `sparql_state` alone reads the query
    text as it is (exploration-logs-v1/v2) and misreads these constructs."""
    return sparql_state(flatten_sparql(compact_iris(q)))


def read_esw(tracks_dir: Path, parser=None) -> list[RawSession]:
    """ESW executed workflows: one session per workflow, steps in execution order, rows from the logged output.

    The logged execution timestamps come from re-running the workflows (almost all gaps are under
    ten seconds), so ESW steps carry no gap. `parser` reads a query's state: `sparql_query_state`
    by default; `sparql_state` reproduces exploration-logs-v1/v2."""
    parser = parser or sparql_query_state
    out = []
    for f in sorted(glob.glob(str(Path(tracks_dir) / '*' / 'workflows_executed' / '*' / '*.json'))):
        d = json.loads(Path(f).read_text())
        raw = RawSession('esw', d['name'], d['worker'])
        for task, items in sorted(d['search_workflow'].items(), key=lambda kv: int(kv[0]) if kv[0].isdigit() else 10**6):
            for x in items:
                st = parser(x['query'])
                e = x['execution']
                st.rows = math.nan if e.get('execution_error') else float(len(e.get('execution_output') or []))
                raw.steps.append(RawStep(st, math.nan, task=str(task)))
        if raw.steps:
            out.append(raw)
    return out


def _keep(key: str, share: float) -> bool:
    """Deterministic sample of sessions."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 16 ** 8 < share


def read_trivago(raw_dir: Path, sessions: int = 10_000, min_steps: int = 3) -> list[RawSession]:
    """trivago sessions: the state is the city and the active filters; item interactions are
    lookups and click-outs are collects (repeats of one interaction collapse to one step).
    Rows: hotels of the city with every filtered property."""
    raw_dir = Path(raw_dir)
    props = {}
    for item, p in pd.read_csv(raw_dir / 'item_metadata.csv').itertuples(index=False):
        props[int(item)] = frozenset(p.split('|'))
    vocab = set().union(*props.values())
    city_items: dict[str, set] = {}
    cols = ['user_id', 'session_id', 'timestamp', 'action_type', 'reference', 'city', 'current_filters', 'impressions']
    ids = None
    chunks = []
    for chunk in pd.read_csv(raw_dir / 'train.csv', usecols=cols, chunksize=2_000_000):
        clk = chunk[chunk.impressions.notna()]
        for city, imp in zip(clk.city, clk.impressions):
            city_items.setdefault(city, set()).update(int(x) for x in imp.split('|'))
        chunk = chunk[[_keep('trivago:' + sid, 0.05) for sid in chunk.session_id]]
        chunks.append(chunk.drop(columns='impressions'))
    d = pd.concat(chunks)
    lengths = d.groupby('session_id').size()
    ids = sorted(lengths[lengths >= min_steps].index)[:sessions]
    d = d[d.session_id.isin(set(ids))].sort_values(['session_id', 'timestamp'], kind='stable')
    by_city = {c: [(i, props.get(i, frozenset())) for i in items] for c, items in city_items.items()}
    out = []
    for sid, g in d.groupby('session_id', sort=True):
        raw = RawSession('trivago', sid, str(g.user_id.iloc[0]))
        last = None
        for t, act, ref, city, filt in zip(g.timestamp, g.action_type, g.reference, g.city, g.current_filters):
            names = [f for f in str(filt).split('|') if f and filt == filt]
            atoms = frozenset(Atom('filter', 'eq', f) for f in names if f in vocab)
            sort = tuple(sorted(f for f in names if f not in vocab))
            if act.startswith('interaction item'):
                kind = 'lookup'
            elif act == 'clickout item':
                kind = 'collect'
            elif act == 'search for item':
                kind = 'lookup'
            elif act == 'search for poi':
                atoms = atoms | {Atom('poi', 'eq', str(ref))}
                kind = ''
            elif act == 'change of sort order':
                kind = 'view'
            else:
                kind = ''
            key = (act, ref, city, atoms)
            if key == last:
                continue
            last = key
            items = by_city.get(city, [])
            need = {a.term for a in atoms if a.field == 'filter'}
            rows = float(sum(1 for _, p in items if need <= p)) if items else math.nan
            st = State(frozenset({city}), atoms, sort, rows=rows)
            raw.steps.append(RawStep(st, float(t), action=kind))
        out.append(raw)
    return out


def read_suss(csv_path: Path, sessions: int = 10_000, min_steps: int = 3) -> list[RawSession]:
    """SUSS-16-17: one step per logged request. A search's state is its terms and facet values;
    record views are lookups; exports, saves and full-text or availability links are collects;
    paging and sorting are views; the thesaurus and home page are browsing."""
    cols = ['id', 'log_id', 'session_id', 'session_length', 'part', 'part_length', 'date', 'user_id',
            'action_length', 'session_step', 'part_step', 'mapping_type', 'label', 'params', 'origin_action']
    d = pd.read_csv(csv_path, header=None, names=cols, usecols=['log_id', 'session_id', 'part', 'date',
                                                                    'mapping_type', 'label', 'params'],
                    dtype=str, keep_default_na=False)
    d['key'] = d.session_id + ':' + d.part
    d = d[[_keep('suss:' + k, 0.08) for k in d.key]]
    collect = {'export_bib', 'export_cite', 'export_mail', 'export_search_mail', 'to_favorites',
               'save_to_multiple_favorites', 'save_search', 'save_search_history', 'goto_fulltext',
               'goto_local_availability', 'goto_google_scholar', 'goto_google_books', 'view_citation'}
    browse = {'goto_thesaurus', 'search_thesaurus', 'goto_home', 'goto_advanced_search', 'goto_about',
              'goto_topic-feeds', 'goto_topic-research', 'goto_topic-research-unique', 'CTS_search', 'CTS_select'}
    view = {'search_change_paging', 'search_change_sorting', 'goto_last_search', 'search_change_nohts',
            'search_change_nohts_2'}
    out = []
    for key, g in d.groupby('key', sort=True):
        steps = []
        for log_id, r in g.groupby('log_id', sort=False):
            acts = r[r.mapping_type == 'action'].label.tolist()
            if not acts:
                continue
            ex = r[r.mapping_type == 'extraction']
            atoms = set()
            for lab, par in zip(ex.label, ex.params):
                if lab.startswith('searchterm'):
                    atoms |= {Atom('term', 'eq', w) for w in re.split(r'[+\s]+', par.lower()) if w}
                elif lab.endswith('_param') and lab not in ('sort_param', 'page_param'):
                    atoms.add(Atom(lab[:-6], 'eq', par.lower()))
            a = acts[0]
            t = pd.Timestamp(r.date.iloc[0]).timestamp()
            steps.append((a, frozenset(atoms), t))
        if len(steps) < min_steps:
            continue
        raw = RawSession('suss', key, key.split(':')[0])
        state = State()
        for a, atoms, t in steps:
            if a.startswith('search') and a not in view and a not in browse:
                state = State(frozenset({'catalogue'}), atoms)
                kind = ''
            elif a in collect:
                kind = 'collect'
            elif a.startswith('view_'):
                kind = 'lookup'
            elif a in browse:
                kind = 'browse'
            else:
                kind = 'view'
            raw.steps.append(RawStep(state, t, action=kind))
        out.append(raw)
        if len(out) >= sessions:
            break
    return out


def read_rda(path: Path, sessions: int = 10_000, min_steps: int = 3) -> list[RawSession]:
    """RDA 2019 sessions with at least one search: a search's state is its terms and facets;
    record views and previews are lookups; data access, export and sharing are collects."""
    import ast
    events: dict[int, list] = {}
    with open(path) as f:
        for line in f:
            try:
                e = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                continue
            events.setdefault(e['session_no'], []).append(e)
    keep = [sid for sid, ev in events.items()
            if len(ev) >= min_steps and any(e['event'] == 'portal_search' for e in ev)]
    keep = set(sorted(keep, key=lambda x: hashlib.sha256(f'rda:{x}'.encode()).hexdigest())[:sessions])
    out = []
    for sid, ev in sorted(events.items()):
        if sid not in keep:
            continue
        ev.sort(key=lambda e: e['timestamp'])
        raw = RawSession('rda', str(sid), str(sid))
        state = State()
        for e in ev:
            t = pd.Timestamp(e['timestamp']).timestamp()
            kind = ''
            if e['event'] == 'portal_search':
                atoms = {Atom('term', 'eq', w) for w in re.findall(r'\w+', (e.get('q') or '').lower())}
                for f in ('filter_class', 'anzsrc', 'spatial', 'advanced'):
                    if e.get(f):
                        atoms.add(Atom(f, 'eq', str(e[f]).lower()))
                if e.get('year_from'):
                    atoms.add(Atom('year', 'ge', str(e['year_from'])))
                if e.get('year_to'):
                    atoms.add(Atom('year', 'le', str(e['year_to'])))
                res = e.get('result_id') or []
                first_page = (e.get('p') or '1') == '1'
                rows = float(len(res)) if first_page and len(res) < 15 else math.nan
                state = State(frozenset({'registry'}), frozenset(atoms), rows=rows)
                if (e.get('p') or '1') != '1':
                    kind = 'view'
            elif e['event'] in ('portal_accessed', 'portal_export', 'portal_social_share'):
                kind = 'collect'
            elif e['event'] in ('portal_view', 'portal_preview', 'portal_view_notfound',
                                'portal_preview_identifier', 'portal_preview_doi'):
                kind = 'lookup'
            else:
                kind = 'browse'
            raw.steps.append(RawStep(state, t, action=kind))
        out.append(raw)
    return out


def read_apd(text_dir: Path) -> list[RawSession]:
    """APD text sessions: searches (the state is the search term), document opens (lookups) and
    notes, highlights and connections (collects). Hover, reading and dragging events are left out.
    Each step's task is the coded strategy (top-down or bottom-up) of the latest topic change."""
    out = []
    for f in sorted(glob.glob(str(Path(text_dir) / '*' / 'UserInteractions' / '*.json'))):
        name = Path(f).stem.replace('_InteractionsLogs', '')
        raw = RawSession('apd', name, name)
        label = ''
        state = State()
        for e in sorted(json.loads(Path(f).read_text()), key=lambda e: e['time']):
            kind = e['InteractionType']
            t = e['time'] / 10  # logged times are tenths of a second (see the dataset README)
            if kind == 'Topic_change':
                label = str(e['ID'])
                continue
            if kind == 'Search':
                state = State(frozenset({'documents'}), frozenset({Atom('term', 'eq', str(e['Text']).lower())}))
                action = ''
            elif kind == 'Doc_open':
                action = 'lookup'
            elif kind in ('Highlight', 'Add note', 'Create Note', 'Connection'):
                action = 'collect'
            else:
                continue
            raw.steps.append(RawStep(state, t, task=label, action=action))
        if raw.steps:
            out.append(raw)
    return out


FIT_EXCLUDED = {'ipums': 'no result sizes, no timestamps, and sessions too short to fit strategies'}
NO_USER_KEY = {'sparc', 'wikidata'}  # releases without a user key: each session is its own user


def _goal_rows(dataset: str, raws) -> list[dict]:
    """Goal metadata carried on the sessions (SParC, CoSQL) as goals.parquet rows."""
    rows = []
    for r in raws:
        g = dict(getattr(r, 'goal', None) or {})
        if not g:
            continue
        text = g.pop('final_question', None) or g.pop('goal', '')
        rows.append(dict(dataset=dataset, session=r.session, user=r.user, goal=text,
                         meta=json.dumps(g, ensure_ascii=False, default=str)))
    return rows


def summarise(steps: pd.DataFrame) -> dict:
    out = {}
    for ds, g in steps.groupby('dataset'):
        s = g[g.action != 'stop']
        lengths = s.groupby('session').size()
        last = s.groupby('session').n_atoms.agg(lambda x: int(x[x > 0].iloc[-1]) if (x > 0).any() else 0)
        out[ds] = dict(sessions=int(lengths.size), steps=int(len(s)), users=int(s.user.nunique()),
                       length_median=float(lengths.median()), length_p90=float(lengths.quantile(0.9)),
                       destination_predicates_median=float(last.median()),
                       no_filter_at_end=round(float((last == 0).mean()), 3),
                       fit_excluded=FIT_EXCLUDED.get(ds, ''),
                       annotations={c: round(float((s[c] != '').mean()), 3)
                                    for c in ('size', 'sel', 'gap', 'progress', 'unusual')},
                       action_mix={k: round(float(v), 4) for k, v in
                                   s[s.step > 0].action.value_counts(normalize=True).items()})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--react-ida', type=Path)
    ap.add_argument('--sqlshare', type=Path, help='a sqlshare_sessions output directory')
    ap.add_argument('--sdss', type=Path, help='skyserver_sessions.csv.gz')
    ap.add_argument('--esw', type=Path, help='the ESW tracks/ directory')
    ap.add_argument('--esw-parser', choices=['query', 'v2'], default='query',
                    help='query: sparql_query_state (default); v2: sparql_state, as in exploration-logs-v1/v2')
    ap.add_argument('--trivago', type=Path, help='the directory with train.csv and item_metadata.csv')
    ap.add_argument('--suss', type=Path, help='suss_16_17.csv')
    ap.add_argument('--rda', type=Path, help='2019_search_log_sessioned.txt')
    ap.add_argument('--apd', type=Path, help='the APD text/ directory')
    ap.add_argument('--dopan', type=Path, help='the IM-OLAP-Sessions snapshot (logs_analysis)')
    ap.add_argument('--ipums', type=Path, help='the IM-OLAP-Sessions snapshot; flagged fit_excluded')
    ap.add_argument('--tableau', type=Path, help='the characterizing-eva-tableau snapshot')
    ap.add_argument('--sparc', type=Path, help='the unpacked sparc/ folder (logs_sparc_wikidata)')
    ap.add_argument('--cosql', type=Path, help='the unpacked cosql_dataset/ folder')
    ap.add_argument('--wikidata', type=Path, help='a *_organic.tsv.gz file or a folder of them')
    ap.add_argument('--wikidata-sessions', type=int, default=10_000)
    ap.add_argument('--sdss-max-steps', type=int, default=200)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.output.exists():
        print(f'{args.output} exists; refusing to overwrite', file=sys.stderr)
        return 1
    from . import logs_analysis as la, logs_sparc_wikidata as lw
    frames, goals = [], []
    if args.react_ida:
        sessions, unusual = read_react_ida(args.react_ida)
        frames.append(annotate(sessions, unusual))
    if args.sqlshare:
        frames.append(annotate(read_sqlshare(args.sqlshare)))
    if args.sdss:
        frames.append(annotate(read_sdss(args.sdss, args.sdss_max_steps)))
    if args.esw:
        frames.append(annotate(read_esw(args.esw, sparql_state if args.esw_parser == 'v2' else sparql_query_state)))
    if args.trivago:
        frames.append(annotate(read_trivago(args.trivago)))
    if args.suss:
        frames.append(annotate(read_suss(args.suss)))
    if args.rda:
        frames.append(annotate(read_rda(args.rda)))
    if args.apd:
        frames.append(annotate(read_apd(args.apd)))
    for name in ('dopan', 'ipums', 'tableau'):
        if getattr(args, name):
            sessions, g = la.load(name, getattr(args, name))
            frames.append(annotate(sessions))
            common = ['dataset', 'session', 'user', 'goal']
            goals += [dict(**{c: r[c] for c in common}, meta=json.dumps(
                {k: v for k, v in r.items() if k not in common and not (isinstance(v, float) and math.isnan(v))},
                ensure_ascii=False, default=str)) for r in g.to_dict('records')]
    for name, read in (('sparc', lw.read_sparc), ('cosql', lw.read_cosql),
                       ('wikidata', lambda p: lw.read_wikidata(p, args.wikidata_sessions))):
        if getattr(args, name):
            raws = read(getattr(args, name))
            frames.append(annotate(raws))
            goals += _goal_rows(name, raws)
    for f in frames:
        logger.info('%s: %d sessions, %d steps', f.dataset.iloc[0], f.session.nunique(), len(f))
    steps = pd.concat(frames, ignore_index=True)
    no_user = steps.dataset.isin(NO_USER_KEY) & (steps.user == '')
    steps.loc[no_user, 'user'] = steps.dataset[no_user] + ':' + steps.session[no_user].astype(str)
    steps['fit_excluded'] = steps.dataset.isin(FIT_EXCLUDED)
    args.output.mkdir(parents=True)
    steps.to_parquet(args.output / 'steps.parquet', index=False)
    if goals:
        pd.DataFrame(goals).to_parquet(args.output / 'goals.parquet', index=False)
    summary = summarise(steps)
    (args.output / 'summary.json').write_text(json.dumps(dict(
        esw_parser=args.esw_parser if args.esw else None, sources=summary,
        no_user_key=sorted(NO_USER_KEY & set(summary))), indent=1))
    mix = pd.crosstab(steps.dataset, steps.action, normalize='index').round(3)
    mix.to_csv(args.output / 'action_mix.csv')
    print(mix.to_string())
    return 0

if __name__ == '__main__':
    sys.exit(main())
