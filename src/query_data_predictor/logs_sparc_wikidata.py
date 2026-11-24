"""Readers for multi-turn text-to-SQL sessions (SParC, CoSQL) and organic Wikidata SPARQL logs.

They return `RawSession`s for `exploration_logs.annotate`, like the readers there.

    sparc     SParC 1.0 (Yu et al., ACL 2019): 4,298 question sequences (train and dev
              released) over the Spider SQLite databases. One session per interaction;
              each turn's gold SQL is a step. Rows by executing the gold SQL on the
              included database: size and sel. No timestamps, so no gap. The goal is the
              sequence's final question and its SQL.
    cosql     CoSQL 1.0 (Yu et al., EMNLP 2019): Wizard-of-Oz dialogues in which a
              crowdworker with a written goal asks questions and an SQL expert answers
              with SQL. One session per dialogue; each SQL the expert ran is a step
              (`cosql_all_info_dialogs.json`, which keeps turn times). Rows by executing
              it: size and sel. Gap is the time between successive SQL turns, so it
              includes the expert's writing time. The goal is the worker's goal text
              and its SQL; a step's task is the dialogue act of the user turn that
              prompted it.
    wikidata  Organic Wikidata SPARQL logs (Malyshev et al., ISWC 2018). The release has
              no user, IP or session key (user agent is 'browser' for almost all organic
              queries), so sessions cannot be cut by inactivity per user. Instead queries
              are chained into streaks (Bonifati, Martens & Timm 2017): a query joins the
              streak whose last query is the most similar one (token Jaccard >= 0.9)
              within the previous 300 seconds. No results are logged and Wikidata has
              changed since, so no size or sel; gap is from the timestamps.

    python -m query_data_predictor.logs_sparc_wikidata --output artifacts/<dir> \\
        --sparc data/sparc/raw/sparc --cosql data/cosql/raw/cosql_dataset \\
        --wikidata data/wikidata_sparql/raw
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import gzip
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import sqlite3
import sys
from urllib.parse import unquote_plus

import numpy as np
import pandas as pd

from .exploration_logs import Atom, RawSession, RawStep, State, annotate, sparql_state, sql_state  # noqa: F401

logger = logging.getLogger(__name__)


@dataclass
class GoalSession(RawSession):
    """A RawSession with the source's goal metadata (the final question, its SQL)."""
    goal: dict = field(default_factory=dict)


def _h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:12]


# ------------------------------------------------------------------ SQLite (SParC, CoSQL)

DQ_STRING = re.compile(r'"((?:[^"]|"")*)"')


def spider_sql_state(sql: str) -> State | None:
    """`sql_state` for Spider-style SQL: double-quoted strings are values, not identifiers."""
    sql = DQ_STRING.sub(lambda m: "'" + m.group(1).replace('""', '"').replace("'", "''") + "'", sql)
    return sql_state(sql.strip().rstrip(';'), dialect='sqlite')


class SqliteRunner:
    """Executes read-only SQL on the release's databases and returns the result's row count.

    Databases are opened read-only and immutable; a statement is aborted after `max_ops`
    virtual-machine steps (NaN rows)."""

    def __init__(self, db_dir: Path, max_ops: int = 20_000_000):
        self.db_dir = Path(db_dir)
        self.max_ops = max_ops
        self.conns: dict[str, sqlite3.Connection | None] = {}

    def _conn(self, db: str):
        if db not in self.conns:
            p = self.db_dir / db / f'{db}.sqlite'
            if not p.exists():
                self.conns[db] = None
            else:
                c = sqlite3.connect(f'file:{p}?mode=ro&immutable=1', uri=True)
                c.text_factory = lambda b: b.decode('utf-8', 'replace')
                self.conns[db] = c
        return self.conns[db]

    def rows(self, db: str, sql: str) -> float:
        c = self._conn(db)
        if c is None:
            return math.nan
        ops = [0]

        def guard():
            ops[0] += 1
            return 1 if ops[0] * 1000 > self.max_ops else 0
        c.set_progress_handler(guard, 1000)
        try:
            cur = c.execute(sql)
            n = 0
            while True:
                chunk = cur.fetchmany(10_000)
                if not chunk:
                    break
                n += len(chunk)
            return float(n)
        except (sqlite3.Error, ValueError, OverflowError):
            return math.nan
        finally:
            c.set_progress_handler(None, 0)

    def close(self):
        for c in self.conns.values():
            if c is not None:
                c.close()


def read_sparc(path: Path) -> list[GoalSession]:
    """SParC train and dev interactions; `path` is the unpacked `sparc/` folder."""
    path = Path(path)
    runner = SqliteRunner(path / 'database')
    out = []
    for split in ('train', 'dev'):
        f = path / f'{split}.json'
        if not f.exists():
            continue
        for k, x in enumerate(json.loads(f.read_text())):
            db = x['database_id']
            raw = GoalSession('sparc', f'{split}:{k}', '', goal=dict(
                db=db, split=split, final_question=x['final']['utterance'], final_sql=x['final']['query'],
                turns=len(x['interaction'])))
            for turn in x['interaction']:
                st = spider_sql_state(turn['query'])
                if st is None:
                    continue
                st.rows = runner.rows(db, turn['query'])
                raw.steps.append(RawStep(st))
            if raw.steps:
                out.append(raw)
    runner.close()
    return out


def read_cosql(path: Path) -> list[GoalSession]:
    """CoSQL dialogues; `path` is the unpacked `cosql_dataset/` folder. Steps are the SQL turns
    in turn order (consecutive identical SQL collapsed). Users are hashed worker ids."""
    path = Path(path)
    runner = SqliteRunner(path / 'database')
    dialogs = json.loads((path / 'cosql_all_info_dialogs.json').read_text())
    split = {}
    for s in ('train', 'dev'):
        f = path / 'sql_state_tracking' / f'cosql_{s}.json'
        if f.exists():
            for x in json.loads(f.read_text()):
                split[x['final']['utterance']] = s
    out = []
    for key in sorted(dialogs):
        d = dialogs[key]
        db = d['db_id']
        turns = sorted(d['turns'], key=lambda t: t['turn_index'])
        workers = [t['userID'] for t in turns if t.get('isUser')]
        raw = GoalSession('cosql', key, _h('cosql:' + workers[0]) if workers else '', goal=dict(
            db=db, split=split.get(d['query_goal'], ''), goal=d['query_goal'], goal_sql=d['sql'],
            turns=len(turns)))
        last_user, last_sql = '', None
        for t in turns:
            if t.get('isUser'):
                last_user = '|'.join(x for x in (t.get('label') or []) if x)
            if not t.get('isSql') or not t.get('rawSql'):
                continue
            sql = t['rawSql'].strip()
            if sql == last_sql:
                continue
            last_sql = sql
            st = spider_sql_state(sql)
            if st is None:
                continue
            st.rows = runner.rows(db, sql)
            raw.steps.append(RawStep(st, float(t['createdAt']), task=last_user))
        if raw.steps:
            out.append(raw)
    runner.close()
    return out


# ------------------------------------------------------------------ Wikidata

TOKEN = re.compile(r'<[^>]*>|\?\w+|"[^"]*"|\w+|[^\s\w]')


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / len(a | b) if a or b else 1.0


def wikidata_streaks(lines, window: float = 300.0, threshold: float = 0.9):
    """Chains of (time, query): each query joins the streak whose last query is the most similar
    (token-set Jaccard >= threshold) among streaks active in the previous `window` seconds.
    `lines` are (query, unix time) pairs in time order."""
    chains: list[list] = []
    tails: list[tuple] = []  # (time, tokens, chain index), one per active chain
    for q, t in lines:
        toks = frozenset(TOKEN.findall(q))
        tails = [x for x in tails if x[0] >= t - window]
        best, score = None, threshold
        for k, (_, tk, ci) in enumerate(tails):
            s = _jaccard(toks, tk)
            if s >= score:
                best, score = k, s
        if best is None:
            chains.append([(t, q)])
            ci = len(chains) - 1
        else:
            ci = tails.pop(best)[2]
            chains[ci].append((t, q))
        tails.append((t, toks, ci))
    return chains


WD_IRI = [
    (re.compile(r'<http://www\.wikidata\.org/entity/([QPL]\d+)>'), r'wd:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/direct/(P\d+)>'), r'wdt:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/statement/(P\d+)>'), r'ps:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/qualifier/(P\d+)>'), r'pq:\1'),
    (re.compile(r'<http://www\.wikidata\.org/prop/(P\d+)>'), r'p:\1'),
]


def compact_iris(q: str) -> str:
    """The release spells out every IRI (no prefixes); `sparql_state` reads the usual prefixed forms."""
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


def wikidata_state(q: str) -> State:
    """`sparql_state` of a query from the release (full IRIs, nested blocks)."""
    return sparql_state(flatten_sparql(compact_iris(q)))


def _wikidata_lines(f: Path):
    with gzip.open(f, 'rt', encoding='utf-8', errors='replace') as fh:
        header = next(fh, '')
        if not header.startswith('anonymizedQuery'):
            raise ValueError(f'{f}: unexpected header {header[:60]!r}')
        for line in fh:
            parts = line.rstrip('\n').split('\t')
            if len(parts) < 4 or parts[2] != 'organic':
                continue
            t = pd.Timestamp(parts[1], tz='UTC').timestamp()
            yield unquote_plus(parts[0]), t


def read_wikidata(path: Path, sessions: int = 10_000, min_steps: int = 3, max_steps: int = 200,
                  window: float = 300.0, threshold: float = 0.9) -> list[RawSession]:
    """Organic Wikidata SPARQL queries chained into streaks; a deterministic sample of `sessions`
    streaks with at least `min_steps` queries. `path` is a `*_organic.tsv.gz` file or a folder of them.
    Streaks are cut at `max_steps` (and marked truncated)."""
    path = Path(path)
    files = sorted(path.glob('*_organic.tsv.gz')) if path.is_dir() else [path]
    cands = []
    for f in files:
        lines = sorted(_wikidata_lines(f), key=lambda x: x[1])
        stem = f.name.split('_organic')[0]
        for k, ch in enumerate(wikidata_streaks(lines, window, threshold)):
            if len(ch) >= min_steps:
                cands.append((hashlib.sha256(f'wikidata:{stem}:{k}'.encode()).hexdigest(), f'{stem}:{k}', ch))
        logger.info('%s: %d queries, %d streaks with >= %d queries', f.name, len(lines),
                    sum(1 for c in cands if c[1].startswith(stem)), min_steps)
    cands.sort(key=lambda c: c[0])
    out = []
    for _, sid, ch in sorted(cands[:sessions], key=lambda c: c[1]):
        raw = RawSession('wikidata', sid, '', truncated=len(ch) > max_steps)
        for t, q in ch[:max_steps]:
            raw.steps.append(RawStep(wikidata_state(q), t))
        raw.queries = [q for _, q in ch[:max_steps]]  # anonymised query text, for examples only
        out.append(raw)
    return out


# ------------------------------------------------------------------ artifact

LICENCES = {
    'sparc': 'CC BY-SA 4.0 (yale-lily.github.io/sparc)',
    'cosql': 'CC BY-SA 4.0 (yale-lily.github.io/cosql)',
    'wikidata': 'CC0 1.0 (iccl.inf.tu-dresden.de/web/Wikidata_SPARQL_Logs/en)',
}
SEGMENTATION = {
    'sparc': 'one session per released interaction (question sequence)',
    'cosql': 'one session per dialogue',
    'wikidata': ('no user, IP or session key in the release, so no per-user inactivity rule; queries chained '
                 'into streaks: a query joins the active streak whose last query has token Jaccard >= 0.9 '
                 'within the previous 300 s. Dev check on 4,000 interval-1 queries: 48.6% find such a '
                 'predecessor, against 4.1% in a window shifted back one week (an upper bound on '
                 'chance links between different people)'),
}
REPLAY = {
    'sparc': 'replayed: gold SQL executed on the released SQLite databases (size, sel)',
    'cosql': 'replayed: expert SQL executed on the released SQLite databases (size, sel)',
    'wikidata': 'not replayable: no results logged and Wikidata has changed since 2017',
}


def summarise(steps: pd.DataFrame, sessions: dict[str, list]) -> dict:
    out = {}
    for ds, g in steps.groupby('dataset'):
        s = g[g.action != 'stop']
        lengths = s.groupby('session').size()
        last = s.groupby('session').n_atoms.last()
        present = [c for c in ('size', 'sel', 'gap', 'progress', 'unusual', 'task') if (s[c] != '').any()]
        raws = sessions[ds]
        out[ds] = dict(
            sessions=int(lengths.size), steps=int(len(s)),
            length_median=float(lengths.median()), length_p90=float(lengths.quantile(0.9)),
            predicates_at_end_median=float(last.median()), predicates_at_end_mean=round(float(last.mean()), 2),
            sessions_ending_with_predicates=round(float((last > 0).mean()), 3),
            truncated=int(sum(r.truncated for r in raws)),
            rows_known=round(float(s.rows.notna().mean()), 3),
            action_mix={k: round(float(v), 3) for k, v in g.action.value_counts(normalize=True).items()},
            annotations_present=present, segmentation=SEGMENTATION[ds], replayability=REPLAY[ds],
            licence=LICENCES[ds])
    return out


def _example(steps: pd.DataFrame, raws: list, ds: str, rng: np.random.Generator, describe) -> str:
    s = steps[(steps.dataset == ds) & (steps.action != 'stop')]
    lengths = s.groupby('session').size()
    ok = sorted(lengths[(lengths >= 5) & (lengths <= 8)].index)
    by_id = {r.session: r for r in raws}
    if not ok:
        return '(no session with 5-8 steps)\n'
    # among those, the sessions with the most distinct actions; one of them at random
    variety = s[s.session.isin(set(ok))].groupby('session').action.nunique()
    best = sorted(variety[variety == variety.max()].index)
    sid = best[int(rng.integers(len(best)))]
    r = by_id[sid]
    g = steps[(steps.dataset == ds) & (steps.session == sid)]
    lines = ['| step | action | size | sel | gap | predicates | detail |', '|---|---|---|---|---|---|---|']
    for k, ((_, row), st) in enumerate(zip(g.iterrows(), r.steps + [None])):
        preds = '' if st is None else '; '.join(sorted(f'{a.field} {a.op} {a.term}' for a in st.state.atoms))[:160]
        det = '' if st is None else describe(r, k)
        lines.append(f'| {row.step} | {row.action} | {row["size"]} | {row.sel} | {row.gap} | {preds} | {det} |')
    goal = getattr(r, 'goal', None)
    head = f'Session `{sid}` ({len(r.steps)} steps).\n\n'
    tail = ''
    if goal:
        tail = '\nGoal: ' + json.dumps({k: v for k, v in goal.items() if k not in ('turns',)}, ensure_ascii=False) + '\n'
    return head + '\n'.join(lines) + '\n' + tail


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--sparc', type=Path)
    ap.add_argument('--cosql', type=Path)
    ap.add_argument('--wikidata', type=Path)
    ap.add_argument('--wikidata-sessions', type=int, default=10_000)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.output.exists():
        print(f'{args.output} exists; refusing to overwrite', file=sys.stderr)
        return 1
    sessions: dict[str, list] = {}
    if args.sparc:
        sessions['sparc'] = read_sparc(args.sparc)
    if args.cosql:
        sessions['cosql'] = read_cosql(args.cosql)
    if args.wikidata:
        sessions['wikidata'] = read_wikidata(args.wikidata, args.wikidata_sessions)
    frames = []
    for ds, raws in sessions.items():
        f = annotate(raws)
        logger.info('%s: %d sessions, %d steps', ds, f.session.nunique(), len(f))
        frames.append(f)
    steps = pd.concat(frames, ignore_index=True)
    args.output.mkdir(parents=True)
    steps.to_parquet(args.output / 'steps.parquet', index=False)
    goals = [dict(dataset=ds, session=r.session, **r.goal) for ds, raws in sessions.items() for r in raws
             if getattr(r, 'goal', None)]
    (args.output / 'goals.json').write_text(json.dumps(goals, indent=1, ensure_ascii=False))
    summary = summarise(steps, sessions)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=1))
    pd.crosstab(steps.dataset, steps.action, normalize='index').round(3).to_csv(args.output / 'action_mix.csv')

    rng = np.random.default_rng(0)

    def sql_detail(r, k):
        st = r.steps[k]
        return f'rows={st.state.rows:g}' if not math.isnan(st.state.rows) else ''

    def wd_detail(r, k):
        q = flatten_sparql(compact_iris(r.queries[k]))
        body = q[q.find('{') + 1:q.rfind('}')].strip()
        return '`' + re.sub(r'\s+', ' ', body)[:150].replace('|', '/') + '`'
    md = ['# Example sessions', '', 'One session per log, drawn with numpy seed 0. '
          'Each is one of the 5-8 step sessions with the most distinct actions. '
          'Predicates are `field op term`; SPARQL fields are Wikidata property ids. The Wikidata detail is the '
          'flattened triple patterns of the anonymised query (the release already replaced string literals and '
          'variable names). No user identifiers are shown.', '']
    for ds, raws in sessions.items():
        md += [f'## {ds}', '', _example(steps, raws, ds, rng, wd_detail if ds == 'wikidata' else sql_detail)]
    (args.output / 'examples.md').write_text('\n'.join(md))
    print(json.dumps({k: {x: v[x] for x in ('sessions', 'steps', 'length_median', 'length_p90')}
                      for k, v in summary.items()}, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
