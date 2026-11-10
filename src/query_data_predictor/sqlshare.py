"""SQLShare query log (Jain et al., SIGMOD 2016) as exploration sessions over single tables.

The release has 11,121 T-SQL statements in `queries.txt` with no owner,
timestamp or session id, the views in `view_script.txt`, and the uploaded
tables under `data/<user>/`. Statements name tables as `[user].[table]`, so the
user is inferred from the schema. The release does not promise that file order
is execution order.

Parsing (sqlglot, T-SQL dialect) keeps a SELECT over one base table, directly or
through views that each select from one table, and turns its WHERE clause into
a state: a conjunction of `column op literal` predicates (LIKE '%x%' becomes
`contains`). Each statement that cannot be read this way is counted under a
reason (parse error, not a select, join, subquery, set operation, disjunction,
unsupported predicate, unknown table).

Sessions are runs of consecutive readable statements by the same user over the
same base table (a simplified form of Peralta et al.'s segmentation); a new
table starts a new session. With `--sessions`, statements come instead from the
timestamped log built by `sqlshare_sessions`, in time order, and a session also
ends where an SDSS session (30 idle minutes) ends.

    python -m query_data_predictor.sqlshare --data data/sqlshare/sqlshare_data_release1 --feasibility
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import sqlglot
from sqlglot import exp

from . import react_ida_gonogo as g

logger = logging.getLogger(__name__)

DELIM = re.compile(r'\r?\n\n\n_{40}\n\n\r?\n')
OPS = {exp.EQ: 'eq', exp.NEQ: 'ne', exp.LT: 'lt', exp.LTE: 'le', exp.GT: 'gt', exp.GTE: 'ge'}
FLIP = {'lt': 'gt', 'le': 'ge', 'gt': 'lt', 'ge': 'le', 'eq': 'eq', 'ne': 'ne'}


@dataclass(frozen=True)
class Pred:
    field: str
    op: str  # eq ne lt le gt ge contains like
    term: str

    def text(self) -> str:
        return f'{self.field} {self.op} {self.term}'


@dataclass
class Query:
    index: int  # position in queries.txt
    user: str
    table: str  # base table, '[user].[name]' lower-cased
    preds: tuple[Pred, ...]
    grouping: tuple[str, ...] = ()
    session: int = -1  # SDSS session id in the timestamped log; -1 in the release


@dataclass
class Session:
    user: str
    table: str
    queries: list[Query] = field(default_factory=list)


class Unreadable(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def split(text: str) -> list[str]:
    return [s.strip() for s in DELIM.split(text) if s.strip()]


def _table_key(t: exp.Table) -> tuple[str, str]:
    """(user, '[user].[table]'), lower-cased; the user is the schema (or the catalog for three-part names)."""
    schema = (t.args.get('db').name if t.args.get('db') else '') or ''
    return schema.lower(), f'[{schema.lower()}].[{t.name.lower()}]'


def _literal(e: exp.Expression) -> str | None:
    if isinstance(e, exp.Paren):
        return _literal(e.this)
    if isinstance(e, exp.Neg) and isinstance(e.this, exp.Literal):
        return '-' + e.this.this
    if isinstance(e, exp.Literal):
        return e.this
    return None


def _column(e: exp.Expression) -> str | None:
    if isinstance(e, exp.Paren):
        return _column(e.this)
    if isinstance(e, exp.Column):
        return e.name.lower().strip('"')
    return None


def _preds(where: exp.Expression | None) -> list[Pred]:
    if where is None:
        return []
    cond = where.this if isinstance(where, exp.Where) else where
    out: list[Pred] = []
    stack = [cond]
    while stack:
        c = stack.pop()
        if isinstance(c, exp.Paren):
            stack.append(c.this)
        elif isinstance(c, exp.And):
            stack += [c.right, c.left]
        elif isinstance(c, exp.Or):
            raise Unreadable('disjunction')
        elif type(c) in OPS:
            op = OPS[type(c)]
            col, lit = _column(c.this), _literal(c.expression)
            if col is None or lit is None:
                col, lit, op = _column(c.expression), _literal(c.this), FLIP[op]
            if col is None or lit is None:
                raise Unreadable('unsupported predicate')
            out.append(Pred(col, op, lit))
        elif isinstance(c, exp.Like):
            col, lit = _column(c.this), _literal(c.expression)
            if col is None or lit is None:
                raise Unreadable('unsupported predicate')
            inner = lit[1:-1] if len(lit) > 1 and lit.startswith('%') and lit.endswith('%') else None
            if inner is not None and '%' not in inner and '_' not in inner:
                out.append(Pred(col, 'contains', inner))
            else:
                out.append(Pred(col, 'like', lit))
        else:
            raise Unreadable('unsupported predicate')
    return out


def _select(tree: exp.Expression) -> exp.Select:
    if isinstance(tree, (exp.Union, exp.Intersect, exp.Except)):
        raise Unreadable('set operation')
    if not isinstance(tree, exp.Select):
        raise Unreadable('not a select')
    if tree.args.get('with_') or tree.args.get('with'):
        raise Unreadable('cte')
    if tree.args.get('joins'):
        raise Unreadable('join')
    return tree


def read_select(sql: str, views: dict[str, tuple[str, tuple[Pred, ...]]] | None = None
                ) -> tuple[str, str, tuple[Pred, ...], tuple[str, ...]]:
    """(user, base table, predicates, group-by columns) for one statement, or Unreadable."""
    views = views or {}
    try:
        tree = sqlglot.parse_one(sql, read='tsql')
    except Exception:
        raise Unreadable('parse error')
    sel = _select(tree)
    src = sel.args.get('from_') or sel.args.get('from')
    if src is None:
        raise Unreadable('no table')
    t = src.this
    if isinstance(t, exp.Subquery):
        raise Unreadable('subquery')
    if not isinstance(t, exp.Table):
        raise Unreadable('no table')
    for sub in sel.find_all(exp.Subquery, exp.Exists):
        raise Unreadable('subquery')
    user, name = _table_key(t)
    preds = list(_preds(sel.args.get('where')))
    seen = set()
    while name in views:  # a view that selects from one table: its predicates are part of the state
        if name in seen:
            raise Unreadable('view cycle')
        seen.add(name)
        name, vpreds = views[name]
        preds = list(vpreds) + preds
    by_field: dict[str, Pred] = {}
    for p in preds:
        if p.field in by_field and by_field[p.field] != p:
            raise Unreadable('two predicates on one column')
        by_field[p.field] = p
    group = sel.args.get('group')
    grouping = tuple(c for c in (_column(e) for e in group.expressions) if c) if group else ()
    return user, name, tuple(sorted(by_field.values(), key=lambda p: (p.field, p.op, p.term))), grouping


def read_views(text: str) -> dict[str, tuple[str, tuple[Pred, ...]]]:
    """View name -> (its source, predicates) for views that select from a single table."""
    views = {}
    for stmt in split(text):
        try:
            tree = sqlglot.parse_one(stmt, read='tsql')
        except Exception:
            continue
        if not isinstance(tree, exp.Create) or (tree.args.get('kind') or '').upper() != 'VIEW':
            continue
        target = tree.this.this if isinstance(tree.this, exp.Schema) else tree.this
        body = tree.expression
        if not isinstance(target, exp.Table) or body is None:
            continue
        try:
            _, src, preds, _ = read_select(body.sql(dialect='tsql'))
        except Unreadable:
            continue
        views[_table_key(target)[1]] = (src, preds)
    return views


def parse_log(root: Path, timed: Path | None = None) -> tuple[list[Query], Counter, dict]:
    """Readable statements from the release, or with `timed` from a `sqlshare_sessions` output directory."""
    views = read_views((root / 'view_script.txt').read_text(encoding='utf-8', errors='replace'))
    if timed is None:
        stmts = split((root / 'queries.txt').read_text(encoding='utf-8', errors='replace'))
        sids = [-1] * len(stmts)
    else:
        d = pd.read_parquet(timed / 'statements.parquet').sort_values(['session_id', 'local_rank'])
        stmts, sids = d.statement.tolist(), d.session_id.tolist()
    tables = released_tables(root)
    out, reasons = [], Counter()
    for i, (sql, sid) in enumerate(zip(stmts, sids)):
        try:
            user, table, preds, grouping = read_select(sql, views)
        except Unreadable as e:
            reasons[e.reason] += 1
            continue
        if table not in tables:
            reasons['unreleased table'] += 1
            continue
        reasons['readable'] += 1
        out.append(Query(i, user, table, preds, grouping, sid))
    return out, reasons, dict(n_statements=len(stmts), n_views=len(views), n_tables=len(set(tables.values())))


def released_tables(root: Path) -> dict[str, Path]:
    """'[user].[table]' -> file, for every uploaded table in the release.

    Files are named `table_<name>` (the name keeps any extension, as queries do);
    `materialized_<view>` files are view snapshots and are skipped, since views are
    resolved through view_script.txt.
    """
    out = {}
    data = root / 'data'
    if not data.exists():
        return out
    for user_dir in data.iterdir():
        if user_dir.is_dir():
            for f in user_dir.iterdir():
                if f.is_file() and not f.name.startswith('materialized_'):
                    # Queries use both the bare name and the file name with its prefix.
                    name = f.name[len('table_'):] if f.name.startswith('table_') else f.name
                    for n in {name, f.name}:
                        out[f'[{user_dir.name.lower()}].[{n.lower()}]'] = f
    return out


def sessions(queries: list[Query]) -> list[Session]:
    out: list[Session] = []
    for q in queries:
        if out and out[-1].user == q.user and out[-1].table == q.table and out[-1].queries[-1].session == q.session:
            out[-1].queries.append(q)
        else:
            out.append(Session(q.user, q.table, [q]))
    return out


def qualifies(s: Session, min_steps: int = 3) -> bool:
    """At least min_steps statements, a filtered endpoint, and an endpoint not already the first state."""
    if len(s.queries) < min_steps:
        return False
    end = s.queries[-1].preds
    if not end:
        return False
    first = next(i for i, q in enumerate(s.queries) if q.preds == end)
    return first >= 1


def feasibility(root: Path, timed: Path | None = None) -> dict:
    queries, reasons, meta = parse_log(root, timed)
    ss = sessions(queries)
    ok = [s for s in ss if qualifies(s)]
    lengths = sorted(len(s.queries) for s in ok)
    distinct = sorted(len({q.preds for q in s.queries}) for s in ok)
    return dict(
        **meta, reasons=dict(reasons.most_common()), n_sessions=len(ss),
        n_sessions_ge3=sum(len(s.queries) >= 3 for s in ss),
        n_qualifying=len(ok), n_users_qualifying=len({s.user for s in ok}),
        n_tables_qualifying=len({s.table for s in ok}),
        length_median=lengths[len(lengths) // 2] if lengths else 0, length_max=max(lengths, default=0),
        distinct_states_median=distinct[len(distinct) // 2] if distinct else 0,
        distinct_states_ge3=sum(d >= 3 for d in distinct),
    )


# ------------------------------------------------------------------ replay

MAX_COLUMNS = 40
MAX_PROFILE = 12


class TableProject(g.Project):
    """One uploaded table, as a REACT-IDA project: vocabulary, profile and masks per column.

    Comparisons follow SQL Server defaults: text is compared case-insensitively
    and trailing blanks are ignored, and a comparison with NULL is false.
    """

    def __init__(self, project_id: int, df: pd.DataFrame):
        df = df.copy()
        df.columns = [str(c).lower().strip() for c in df.columns]
        df = df.loc[:, ~df.columns.duplicated()]
        self.id = project_id
        self.df = df.reset_index(drop=True)
        self.n = len(self.df)
        self.keys = list(self.df.columns[:MAX_COLUMNS])
        self._masks = {}
        self._str = {}
        self.profile = self._encode_profile()
        self.vocabulary = self._build_vocabulary()
        self.vocab_matrix = (np.stack([self.mask_atom(a) for a in self.vocabulary]).astype(np.float32)
                             if self.vocabulary else np.zeros((0, self.n), dtype=np.float32))
        self._interest_cache = {}

    def _text(self, c: str) -> pd.Series:
        if c not in self._str:
            self._str[c] = self.df[c].astype(str).str.lower().str.rstrip()
        return self._str[c]

    def mask_atom(self, atom: g.Atom) -> np.ndarray:
        if atom in self._masks:
            return self._masks[atom]
        col = self.df[atom.field]  # KeyError: the query names a column the table lacks
        notna = col.notna().to_numpy()
        t = atom.term.lower().rstrip()
        if atom.op == 'like':
            pattern = '^' + ''.join('.*' if ch == '%' else '.' if ch == '_' else re.escape(ch) for ch in t) + '$'
            m = self._text(atom.field).str.match(pattern).fillna(False).to_numpy(dtype=bool)
        elif atom.op in ('contains', 'startswith', 'endswith'):
            s = self._text(atom.field)
            m = {'contains': lambda: s.str.contains(t, regex=False), 'startswith': lambda: s.str.startswith(t),
                 'endswith': lambda: s.str.endswith(t)}[atom.op]().fillna(False).to_numpy(dtype=bool)
        else:
            op = {'eq': np.equal, 'ne': np.not_equal, 'gt': np.greater, 'ge': np.greater_equal,
                  'lt': np.less, 'le': np.less_equal}[atom.op]
            try:
                if not pd.api.types.is_numeric_dtype(col):
                    raise ValueError
                value, values = float(t), col.to_numpy(dtype=float)
            except ValueError:
                value, values = t, self._text(atom.field).to_numpy()
            with np.errstate(invalid='ignore'):
                m = np.asarray(op(values, value), dtype=bool)
        m = m & notna
        self._masks[atom] = m
        return m

    def _encode_profile(self) -> list[np.ndarray]:
        """One-hot per profile column: top 30 values (deciles for numbers) plus other and null."""
        out = []
        cols = [c for c in self.keys if self.df[c].nunique() > 1][:MAX_PROFILE]
        for c in cols:
            s = self.df[c]
            if pd.api.types.is_numeric_dtype(s) and s.nunique() > 30:
                edges = np.unique(s.dropna().quantile(np.linspace(0.1, 0.9, 9)).to_numpy())
                codes = np.searchsorted(edges, s.fillna(0).to_numpy(), side='right')
                width = len(edges) + 2
            else:
                top = s.value_counts().index[:30]
                codes = np.full(self.n, len(top), dtype=np.int64)
                for i, v in enumerate(top):
                    codes[(s == v).to_numpy()] = i
                width = len(top) + 2
            codes = np.where(s.isna().to_numpy(), width - 1, codes)
            onehot = np.zeros((self.n, width), dtype=np.float32)
            onehot[np.arange(self.n), codes] = 1
            out.append(onehot)
        return out

    def _build_vocabulary(self) -> list[g.Atom]:
        atoms: list[g.Atom] = []
        for c in self.keys:
            s = self.df[c]
            if pd.api.types.is_numeric_dtype(s):
                vc = s.value_counts()
                atoms += [g.Atom(c, 'eq', g._num(v)) for v, k in vc.items() if k >= 2][:50]
                for q in np.unique(s.dropna().quantile(np.linspace(0.1, 0.9, 9)).to_numpy()):
                    atoms += [g.Atom(c, 'ge', g._num(q)), g.Atom(c, 'lt', g._num(q))]
            else:
                vc = s.astype(str).str.lower().str.rstrip()[s.notna()].value_counts()
                atoms += [g.Atom(c, 'eq', v) for v, k in vc.items() if k >= 2][:100]
                atoms += [g.Atom(c, 'ne', v) for v in vc.index[:5]]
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


def read_table(path: Path) -> pd.DataFrame:
    """A table upload: a header row, then rows separated by the header's delimiter (comma or tab).

    Ragged rows (more fields than the header) are skipped, as the service would
    have rejected them on upload.
    """
    with open(path, encoding='utf-8', errors='replace') as fh:
        header = fh.readline()
    sep = '\t' if header.count('\t') > header.count(',') else ','
    return pd.read_csv(path, sep=sep, on_bad_lines='skip', low_memory=False, encoding='utf-8',
                       encoding_errors='replace')


def _atoms(preds) -> tuple[g.Atom, ...]:
    return tuple(g.Atom(p.field, p.op, p.term) for p in preds)


def replay(root: Path, min_steps: int = 3, timed: Path | None = None
           ) -> tuple[dict[int, TableProject], list[g.Session], Counter, dict]:
    """Qualifying sessions as REACT-IDA sessions: one filter or group step per change of state.

    Consecutive statements with the same predicates and grouping are one state (a
    re-issued query with other columns is not a move). A step's field is the first
    attribute whose predicate changed.
    """
    queries, reasons, meta = parse_log(root, timed)
    tables = released_tables(root)
    drops: Counter = Counter()
    projects: dict[int, TableProject] = {}
    pid_of: dict[Path, int] = {}
    users: dict[str, int] = {}
    out: list[g.Session] = []
    for sid, s in enumerate(sessions(queries)):
        states = []
        for q in s.queries:
            st = (q.preds, q.grouping[:1])
            if not states or states[-1] != st:
                states.append(st)
        if len(states) < min_steps:
            drops['fewer than 3 states'] += 1
            continue
        f = tables[s.table]
        if f not in pid_of:
            try:
                projects[len(pid_of)] = TableProject(len(pid_of), read_table(f))
            except Exception as e:  # unreadable upload
                logger.info('cannot load %s: %s', f, e)
                pid_of[f] = -1
                continue
            pid_of[f] = len(pid_of)
        pid = pid_of[f]
        if pid < 0:
            drops['table does not load'] += 1
            continue
        p = projects[pid]
        try:
            steps, prev = [], ((), ())
            for preds, grouping in states:
                atoms = _atoms(preds)
                changed = [a.field for a in atoms if a not in prev[0]] + \
                          [a.field for a in prev[0] if a.field not in {b.field for b in atoms}]
                kind = 'filter' if preds != prev[0] or not grouping else 'group'
                fld = changed[0] if changed else (grouping[0] if grouping else None)
                steps.append(g.Step(kind, fld, atoms, grouping, p.mask(atoms), prev[0], prev[1]))
                prev = (atoms, grouping)
        except KeyError:
            drops['column not in table'] += 1
            continue
        uid = users.setdefault(s.user, len(users))
        sess = g.Session(sid, uid, pid, True, steps)
        lab = g.label(sess, p.n)
        if lab is None:
            drops['no filtered endpoint'] += 1
            continue
        if lab.arrival < 1:
            drops['endpoint reached at the first state'] += 1
            continue
        out.append(sess)
    meta = dict(meta, parse_reasons=dict(reasons.most_common()), session_drops=dict(drops.most_common()),
                n_sessions=len(out), n_users=len({s.user_id for s in out}),
                n_tables=len({s.project_id for s in out}))
    return projects, out, drops, meta


METHODS = ['random', 'current', 'crowd', 'insight_global', 'insight_context', 'predicate_relax',
           'attention_belief', 'goal_recog', 'goal_recog_beta387', 'goal_recog_prior']
# Pre-registered comparisons (search-paper/sqlshare-prereg.md): (method, reference, slice).
RULES = [('goal_recog', 'insight_global', '1 step'), ('goal_recog', 'insight_global', '>=2 steps'),
         ('goal_recog', 'current', '1 step'), ('goal_recog', 'predicate_relax', '1 step'),
         ('goal_recog', 'predicate_relax', '>=2 steps')]


def rules(points: pd.DataFrame) -> list[str]:
    from scipy.stats import wilcoxon
    lines = []
    for m, ref, sl in RULES:
        sel = (points.steps_before == 1) if sl == '1 step' else (points.steps_before >= 2)
        sub = points[sel & (points.observed >= 1)]
        per = sub.pivot_table(index='session_id', columns='method', values='hitk', aggfunc='mean')
        d = (per[m] - per[ref]).dropna()
        p = float(wilcoxon(d[d != 0]).pvalue) if (d != 0).sum() > 0 else 1.0
        lines.append(f'{sl}: {m} {per[m].mean():.2f} vs {ref} {per[ref].mean():.2f} '
                     f'(gap {d.mean():+.2f}, p={p:.3g}, n={len(d)} sessions, {sub.user_id.nunique()} users)')
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, default=Path('data/sqlshare/sqlshare_data_release1'))
    ap.add_argument('--sessions', type=Path,
                    help='a sqlshare_sessions output directory: use its timestamped statements and SDSS sessions')
    ap.add_argument('--feasibility', action='store_true', help='parse and segment only; print the counts')
    ap.add_argument('--replay', action='store_true', help='also load the tables and label sessions; print the counts')
    ap.add_argument('--output', type=Path, help='run the evaluation and write it here')
    ap.add_argument('--top-k', type=int, default=g.TOP_K)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    logging.getLogger('sqlglot').setLevel(logging.ERROR)
    if args.feasibility:
        print(json.dumps(feasibility(args.data, args.sessions), indent=1))
        return 0
    if args.output is not None and args.output.exists():
        print(f'{args.output} exists; output directories are never overwritten', file=sys.stderr)
        return 1
    projects, sess, _, meta = replay(args.data, timed=args.sessions)
    if args.sessions is not None:
        meta['sessions_source'] = str(args.sessions)
    lab = {s.session_id: g.label(s, projects[s.project_id].n) for s in sess}
    arrivals = sorted(l.arrival for l in lab.values())
    meta.update(arrival_median=arrivals[len(arrivals) // 2] if arrivals else None,
                arrival_ge2=sum(a >= 2 for a in arrivals),
                states_median=sorted(len(s.steps) for s in sess)[len(sess) // 2] if sess else None,
                oracle_ge_hit=sum(g.oracle(projects[s.project_id], lab[s.session_id].mask) >= g.HIT_JACCARD
                                  for s in sess))
    print(json.dumps(meta, indent=1))
    if args.output is None:
        return 0
    from . import react_ida_recognition as r
    betas = r.prepare(projects, sess)
    labels, points = g.evaluate(projects, sess, METHODS, args.top_k)
    table, _ = g.summarise(labels, points, METHODS)
    args.output.mkdir(parents=True)
    labels.to_csv(args.output / 'labels.csv', index=False)
    points.to_csv(args.output / 'points.csv', index=False)
    table.to_csv(args.output / 'summary.csv', index=False)
    (args.output / 'config.json').write_text(json.dumps(dict(
        methods=METHODS, top_k=args.top_k, meta=meta, betas_leave_user_out={str(k): v for k, v in betas.items()}),
        indent=1))
    lines = ['# SQLShare destination recovery', '', '```', json.dumps(meta, indent=1), '```', '',
             'Pre-registered comparisons (hit@5, paired Wilcoxon over sessions):', '']
    lines += [f'- {l}' for l in rules(points)] + ['']
    for population in [p for p in table.population.unique() if p == 'all']:
        sub = table[table.population == population]
        show = sub.pivot_table(index='method', columns='slice', values='hitk')
        n = sub.groupby('slice').sessions.max().to_dict()
        show.columns = [f'{c} (n={n[c]})' for c in show.columns]
        lines += [f'hit@{args.top_k}, {population} sessions:', '', g._markdown(show), '']
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
