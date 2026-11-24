"""Exploratory Search Workflows (Lissandrini, Prando, Silvello; J. Web Semantics 2025) as goal sessions.

ESW (zenodo.org/records/7913378) has SPARQL queries over Wikidata written by
students solving assigned multi-step tasks ("Identify the BGP for cultural
movement", "how many sculptures per movement ..."). `workflows_executed` holds
each workflow's queries per task step with their results; `ground_truths` holds
the expected answer of each step for 25 of the 45 topics.

A session is one task step of one workflow: its queries in order, ending at the
step's gold answer. There is no table to replay queries against, so the rows
are the Wikidata items and properties any worker on the topic saw in a result,
plus the gold answers, and:

- a query's state is a conjunction of atoms read from its graph patterns
  (`?x wdt:P31 wd:Q5` -> `wdt:P31 eq wd:Q5`; `wd:Q5 ?p ?o` -> `describe eq
  wd:Q5`; `wd:Q5 wdt:P27 ?c` -> `wdt:P27^ eq wd:Q5`; `?x wdt:P27 ?c` ->
  `wdt:P27? exists`; FILTER and VALUES clauses as one atom each; label
  triples are dropped);
- a query's rows are the items in its actual result;
- an atom's rows, which the methods use to build candidates, are the items
  returned by queries of *other* workers on the topic that contain the atom
  (so a worker's own future results never leak into the candidates).

The destination is the gold answer's items (the URI of a `single` or `set`
answer, the items a `referred` answer refers to); its filters are those of the
step's query whose result is closest to it, and the session arrives at the
first query that reaches that closeness. Steps whose best query has Jaccard
below 0.5 with the gold are dropped (the student never retrieved the answer).

Workers are split by a fixed hash of their id: buckets 0-2 of 10 are dev.

    python -m query_data_predictor.esw_log --data data/esw/raw/esw/tracks --feasibility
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
import sys

import numpy as np
import pandas as pd

from . import react_ida_gonogo as g

logger = logging.getLogger(__name__)

DEV_BUCKETS = 3  # of 10
LABEL_PREDICATES = {'sc:name', 'schema:name', 'rdfs:label', 'skos:altlabel', 'schema:description',
                    'wikibase:sitelinks', '<http://schema.org/name>', '<http://schema.org/description>',
                    '<http://www.w3.org/2000/01/rdf-schema#label>', '<http://www.w3.org/2004/02/skos/core#altlabel>'}
ENTITY = 'http://www.wikidata.org/entity/'
PROP = 'http://www.wikidata.org/prop/direct/'
MAX_VOCABULARY = 400
PROFILE_ATOMS = 12


def split(worker: str) -> str:
    return 'dev' if int(hashlib.sha256(worker.encode()).hexdigest()[:8], 16) % 10 < DEV_BUCKETS else 'heldout'


def norm_topic(t: str) -> str:
    return re.sub(r'[^a-z0-9]', '', t.lower().replace("workflow's name:", ''))


def short(uri: str) -> str | None:
    """A Wikidata IRI as `wd:Q..` or `wdt:P..`; None for anything else."""
    uri = uri.strip('<>')
    if uri.startswith(ENTITY):
        return 'wd:' + uri[len(ENTITY):]
    if uri.startswith(PROP):
        return 'wdt:' + uri[len(PROP):]
    return None


# ------------------------------------------------------------------ SPARQL -> atoms

TOKEN = re.compile(r'''
    (?P<iri><[^>\s]*>)
  | (?P<lit>"(?:[^"\\]|\\.)*"(?:@[\w-]+|\^\^\S+)?|'(?:[^'\\]|\\.)*'(?:@[\w-]+)?)
  | (?P<var>[?$]\w+)
  | (?P<path>[(^!]*(?:[A-Za-z_][\w-]*)?:[\w-]*(?:[)*+?]*[/|][(^!]*(?:[A-Za-z_][\w-]*)?:[\w-]*)*[)*+?]*)
  | (?P<num>-?\d+(?:\.\d+)?)
  | (?P<word>[A-Za-z_]\w*)
  | (?P<punct>[{}.;,()]|[<>!=]=?|&&|\|\||[*+/-])
''', re.X)
KEYWORDS = {'select', 'distinct', 'where', 'limit', 'offset', 'order', 'by', 'group', 'having', 'asc', 'desc',
            'optional', 'union', 'minus', 'filter', 'values', 'bind', 'as', 'count', 'sum', 'avg', 'min', 'max',
            'sample', 'group_concat', 'ask', 'describe', 'construct', 'prefix', 'base', 'service', 'graph',
            'not', 'exists', 'in', 'reduced', 'separator'}


def tokens(sparql: str) -> list[tuple[str, str]]:
    text = '\n'.join(l for l in sparql.splitlines() if not l.strip().lower().startswith('prefix'))
    text = re.sub(r'(^|\s)#[^\n]*', ' ', text)
    out = []
    for m in TOKEN.finditer(text):
        kind = m.lastgroup
        val = m.group()
        if kind == 'word' and val.lower() == 'a':
            kind, val = 'path', 'rdf:type'
        extra = 0
        if kind == 'path':  # a path token may swallow the ')' that closes a bracket around it
            while val.endswith(')') and val.count(')') > val.count('('):
                val, extra = val[:-1], extra + 1
        out.append((kind, val))
        out.extend([('punct', ')')] * extra)
    return out


def _balanced(toks: list[tuple[str, str]], i: int, open_: str, close: str) -> int:
    """Index just past the bracket group that starts at toks[i] (an `open_`)."""
    depth = 0
    for j in range(i, len(toks)):
        if toks[j][1] == open_:
            depth += 1
        elif toks[j][1] == close:
            depth -= 1
            if depth == 0:
                return j + 1
    return len(toks)


def _term(kind: str, val: str) -> tuple[str, str]:
    """('var'|'const', normalised text)."""
    if kind == 'var':
        return 'var', '?'
    if kind == 'iri':
        return 'const', short(val) or val
    return 'const', val


def atoms(sparql: str) -> tuple[g.Atom, ...]:
    """The conjunction of constraints a query's WHERE clause states (see the module docstring)."""
    toks = tokens(sparql)
    start = next((i for i, (_, v) in enumerate(toks) if v == '{'), None)
    if start is None:
        return ()
    out: list[g.Atom] = []
    i, triple = start + 1, []
    while i < len(toks):
        kind, val = toks[i]
        low = val.lower()
        if kind == 'word' and low in ('filter', 'bind', 'having'):
            j = i + 1
            if j < len(toks) and toks[j][0] == 'word' and toks[j][1].lower() in ('not', 'exists', 'regex', 'contains',
                                                                               'lang', 'langmatches', 'isliteral',
                                                                               'str', 'year', 'bound'):
                j += 1
                if toks[j - 1][1].lower() == 'not':
                    j += 1  # NOT EXISTS
            if j < len(toks) and toks[j][1] in ('(', '{'):
                end = _balanced(toks, j, toks[j][1], ')' if toks[j][1] == '(' else '}')
            else:
                end = j
            if low == 'filter':
                body = toks[i + 1:end]
                names: dict[str, str] = {}
                text = ' '.join(names.setdefault(v, f'?v{len(names)}') if k == 'var' else
                                (_term(k, v)[1] if k in ('iri', 'path') else v.lower()) for k, v in body)
                if not re.search(r'lang|isliteral', text, re.I):  # label housekeeping
                    out.append(g.Atom('filter', 'eq', text))
            i, triple = end, []
            continue
        if kind == 'word' and low == 'values':
            j = i + 1
            while j < len(toks) and toks[j][1] != '{':
                j += 1
            end = _balanced(toks, j, '{', '}')
            consts = sorted({_term(k, v)[1] for k, v in toks[j + 1:end - 1] if k in ('iri', 'path', 'lit', 'num')})
            out.append(g.Atom('values', 'in', ' '.join(consts)))
            i, triple = end, []
            continue
        if kind == 'word' and low in ('group', 'order', 'limit', 'offset'):
            break
        if val in ('{', '}') or (kind == 'word' and low in ('optional', 'union', 'minus', 'service', 'graph')):
            i, triple = i + 1, []
            continue
        if val == '.':
            triple = []
        elif val == ';':
            triple = triple[:1]
        elif val == ',':
            triple = triple[:2]
        elif kind in ('iri', 'lit', 'var', 'path', 'num'):
            if len(triple) == 3:  # no separator after a full triple
                triple = []
            triple.append(_term(kind, val))
            if len(triple) == 3:
                out.extend(_triple_atom(*triple))
        i += 1
    return tuple(sorted(dict.fromkeys(out), key=lambda a: (a.field, a.op, a.term)))


def _triple_atom(s, p, o) -> list[g.Atom]:
    (sk, sv), (pk, pv), (ok, ov) = s, p, o
    if pk == 'const' and pv.lower() in LABEL_PREDICATES:
        return []
    if pk == 'var':
        if sk == 'const':
            return [g.Atom('describe', 'eq', sv)]
        if ok == 'const':
            return [g.Atom('describe^', 'eq', ov)]
        return []
    if sk == 'var' and ok == 'const':
        return [g.Atom(pv, 'eq', ov)]
    if sk == 'const' and ok == 'var':
        return [g.Atom(pv + '^', 'eq', sv)]
    if sk == 'var' and ok == 'var':
        return [g.Atom(pv + '?', 'exists', '')]
    return [g.Atom('triple', 'eq', f'{sv} {pv} {ov}')]


def result_items(output) -> set[str]:
    """Wikidata items and properties anywhere in a result (rows of [variable, value] pairs)."""
    out = set()
    for row in output or []:
        for pair in row:
            if len(pair) == 2 and isinstance(pair[1], str):
                s = short(pair[1])
                if s:
                    out.add(s)
    return out


def gold_items(answer: dict) -> set[str] | None:
    """The items a ground-truth answer names; None for yes/no answers."""
    if answer.get('check') == 'ask':
        return None
    out = set()
    for v in answer.get('values', []):
        if not isinstance(v, dict):
            continue
        for key in ('uri', 'refers_to'):
            if isinstance(v.get(key), str) and short(v[key]):
                out.add(short(v[key]))
    return out or None


# ------------------------------------------------------------------ loading

@dataclass
class EswQuery:
    text: str
    atoms: tuple[g.Atom, ...]
    items: frozenset
    timestamp: str
    error: bool


@dataclass
class Workflow:
    name: str
    year: str
    worker: str
    topic: str
    goals: dict[str, str]
    steps: dict[str, list[EswQuery]] = field(default_factory=dict)


def load_workflows(root: Path) -> list[Workflow]:
    out = []
    for year in sorted(p.name for p in root.iterdir() if p.is_dir()):
        for f in sorted((root / year / 'workflows_executed').glob('*/*.json')):
            d = json.loads(f.read_text())
            ev = root / year / 'workflows_evaluated' / f.parent.name / f.name
            goals = json.loads(ev.read_text()).get('goals', {}) if ev.exists() else {}
            w = Workflow(d['name'], year, d['worker'], d['topic'], goals)
            for step, qs in d['search_workflow'].items():
                w.steps[step] = [EswQuery(q['query'], atoms(q['query']),
                                          frozenset(result_items(q['execution'].get('execution_output'))),
                                          str(q['execution'].get('execution_timestamp', '')),
                                          q['execution'].get('execution_error') is not None)
                                 for q in qs]
            out.append(w)
    return out


def load_gold(root: Path) -> dict[str, dict[str, set[str] | None]]:
    """Topic (normalised) -> step -> gold items."""
    out = {}
    for f in sorted(root.glob('*/ground_truths/*.json')):
        d = json.loads(f.read_text())
        out[norm_topic(d['description'])] = {s: gold_items(a) if isinstance(a, dict) else None
                                             for s, a in d['results'].items()}
    return out


class ObservedProject(g.Project):
    """A topic's items as rows; an atom's rows are what other workers' queries with that atom returned."""

    def __init__(self, project_id: int, universe: list[str], atom_rows: dict[g.Atom, set[str]]):
        self.id = project_id
        self.items = universe
        self.index = {u: i for i, u in enumerate(universe)}
        self.n = len(universe)
        self.df = pd.DataFrame(index=range(self.n))
        self._masks: dict[g.Atom, np.ndarray] = {}
        self._rows = atom_rows
        self.vocabulary = self._build_vocabulary()
        self.vocab_matrix = (np.stack([self.mask_atom(a) for a in self.vocabulary]).astype(np.float32)
                             if self.vocabulary else np.zeros((0, self.n), dtype=np.float32))
        self.profile = self._encode_profile()
        self._interest_cache = {}

    def rows(self, items) -> np.ndarray:
        m = np.zeros(self.n, dtype=bool)
        idx = [self.index[u] for u in items if u in self.index]
        m[idx] = True
        return m

    def mask_atom(self, atom: g.Atom) -> np.ndarray:
        if atom not in self._masks:
            self._masks[atom] = self.rows(self._rows.get(atom, ()))
        return self._masks[atom]

    def _build_vocabulary(self) -> list[g.Atom]:
        seen, out = set(), []
        for a in sorted(self._rows, key=lambda a: (-len(self._rows[a]), a.field, a.term)):
            m = self.mask_atom(a)
            k = int(m.sum())
            if k == 0 or k == self.n:
                continue
            h = hashlib.blake2b(np.packbits(m).tobytes(), digest_size=12).digest()
            if h not in seen:
                seen.add(h)
                out.append(a)
            if len(out) >= MAX_VOCABULARY:
                break
        return out

    def _encode_profile(self) -> list[np.ndarray]:
        """Membership in the largest vocabulary atoms, one-hot, as the row profile."""
        out = []
        for a in self.vocabulary[:PROFILE_ATOMS]:
            m = self.mask_atom(a)
            out.append(np.stack([m, ~m], axis=1).astype(np.float32))
        return out or [np.ones((self.n, 1), dtype=np.float32)]


def replay(root: Path, which_split: str = 'dev', min_steps: int = 3
           ) -> tuple[dict[int, ObservedProject], list[g.Session], dict[int, g.Label], dict, dict[int, dict]]:
    workflows = load_workflows(root)
    gold = load_gold(root)
    queries = [q for w in workflows for qs in w.steps.values() for q in qs]
    meta: dict = dict(
        workflows=len(workflows), workers=len({w.worker for w in workflows}),
        topics=len({norm_topic(w.topic) for w in workflows}), topics_with_gold=len(gold),
        workflows_with_gold=sum(norm_topic(w.topic) in gold for w in workflows),
        queries=len(queries), queries_with_atoms=sum(bool(q.atoms) for q in queries),
        queries_with_items=sum(bool(q.items) for q in queries),
        atom_fields=dict(Counter(re.sub(r'P\d+', 'P*', a.field) for q in queries for a in q.atoms).most_common(12)),
    )
    by_topic: dict[str, list[Workflow]] = defaultdict(list)
    for w in workflows:
        by_topic[norm_topic(w.topic)].append(w)

    drops: Counter = Counter()
    projects: dict[int, ObservedProject] = {}
    sessions: list[g.Session] = []
    labels: dict[int, g.Label] = {}
    info: dict[int, dict] = {}
    users: dict[str, int] = {}
    for topic, ws in sorted(by_topic.items()):
        if topic not in gold:
            drops['workflow on a topic without gold'] += len(ws)
            continue
        universe = sorted(set().union(*(q.items for w in ws for qs in w.steps.values() for q in qs),
                                      *(v for v in gold[topic].values() if v)))
        for w in ws:
            if split(w.worker) != which_split:
                continue
            others: dict[g.Atom, set[str]] = defaultdict(set)
            for o in ws:
                if o.worker == w.worker:
                    continue
                for qs in o.steps.values():
                    for q in qs:
                        for a in q.atoms:
                            others[a] |= q.items
            pid = len(projects)
            p = ObservedProject(pid, universe, dict(others))
            projects[pid] = p
            for step, qs in w.steps.items():
                target = gold[topic].get(step)
                if target is None:
                    drops['step without an item answer'] += 1
                    continue
                qs = [q for q in qs if not q.error]
                if len(qs) < min_steps:
                    drops['fewer than 3 queries'] += 1
                    continue
                gm = p.rows(target)
                steps, prev = [], ()
                for q in qs:
                    changed = [a.field for a in q.atoms if a not in prev] + \
                              [a.field for a in prev if a.field not in {b.field for b in q.atoms}]
                    steps.append(g.Step('filter', changed[0] if changed else None, q.atoms, (), p.rows(q.items), prev, ()))
                    prev = q.atoms
                js = [g.jaccard(s.mask, gm) for s in steps]
                best = max(js)
                if best < g.HIT_JACCARD:
                    drops['gold never retrieved'] += 1
                    continue
                arrival = js.index(best)
                if arrival < 1:
                    drops['gold reached at the first query'] += 1
                    continue
                sid = len(sessions)
                uid = users.setdefault(w.worker, len(users))
                sessions.append(g.Session(sid, uid, pid, True, steps))
                labels[sid] = g.Label(gm, steps[arrival].filters, arrival)
                info[sid] = dict(workflow=w.name, worker=w.worker, topic=topic, step=step, year=w.year,
                                 goal=w.goals.get(step, ''), gold_size=int(gm.sum()), best_jaccard=best)
    meta.update(split=which_split, session_drops=dict(drops.most_common()), n_sessions=len(sessions),
                n_users=len({s.user_id for s in sessions}), n_topics=len({v['topic'] for v in info.values()}))
    return projects, sessions, labels, meta, info


def describe(projects, sessions, labels, meta, info) -> dict:
    arrivals = sorted(l.arrival for l in labels.values())
    n = len(sessions)
    return dict(
        meta,
        queries_per_session_median=sorted(len(s.steps) for s in sessions)[n // 2] if n else None,
        arrival_median=arrivals[n // 2] if n else None, arrival_ge2=sum(a >= 2 for a in arrivals),
        gold_size_median=sorted(v['gold_size'] for v in info.values())[n // 2] if n else None,
        destination_atoms_median=sorted(len(l.filters) for l in labels.values())[n // 2] if n else None,
        universe_median=sorted(projects[s.project_id].n for s in sessions)[n // 2] if n else None,
        vocabulary_median=sorted(len(projects[s.project_id].vocabulary) for s in sessions)[n // 2] if n else None,
        oracle_ge_hit=sum(g.oracle(projects[s.project_id], labels[s.session_id].mask) >= g.HIT_JACCARD
                          for s in sessions if projects[s.project_id].vocabulary),
    )


METHODS = ['random', 'current', 'crowd', 'insight_global', 'insight_context', 'predicate_relax',
           'attention_belief', 'goal_recog', 'goal_recog_crowd', 'goal_recog_prior']


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, default=Path('data/esw/raw/esw/tracks'))
    ap.add_argument('--split', choices=['dev', 'heldout'], default='dev')
    ap.add_argument('--prereg', type=Path, help='the frozen pre-registration; required for --split heldout')
    ap.add_argument('--feasibility', action='store_true', help='build sessions and print the counts only')
    ap.add_argument('--output', type=Path, help='run the evaluation and write it here')
    ap.add_argument('--top-k', type=int, default=g.TOP_K)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if args.split == 'heldout' and (args.prereg is None or not args.prereg.exists()):
        print('the held-out split runs only against a frozen pre-registration (--prereg FILE)', file=sys.stderr)
        return 1
    if args.output is not None and args.output.exists():
        print(f'{args.output} exists; output directories are never overwritten', file=sys.stderr)
        return 1
    projects, sessions, labels, meta, info = replay(args.data, args.split)
    summary = describe(projects, sessions, labels, meta, info)
    print(json.dumps(summary, indent=1))
    if args.feasibility or args.output is None:
        return 0
    from . import react_ida_recognition as r
    betas = r.prepare(projects, sessions, labels)
    key = lambda s: (info[s.session_id]['topic'], info[s.session_id]['step'])  # noqa: E731
    lab_df, points = g.evaluate(projects, sessions, METHODS, args.top_k, labels=labels, crowd_key=key)
    for c in ('topic', 'step', 'year', 'goal', 'gold_size'):
        lab_df[c] = lab_df.session_id.map(lambda i: info[i][c])
    table, _ = g.summarise(lab_df, points, METHODS)
    args.output.mkdir(parents=True)
    lab_df.to_csv(args.output / 'labels.csv', index=False)
    points.to_csv(args.output / 'points.csv', index=False)
    table.to_csv(args.output / 'summary.csv', index=False)
    (args.output / 'config.json').write_text(json.dumps(dict(
        methods=METHODS, top_k=args.top_k, split=args.split, prereg=str(args.prereg) if args.prereg else None,
        meta=summary, betas_leave_user_out={str(k): v for k, v in betas.items()}), indent=1, default=str))
    sub = table[table.population == 'all']
    show = sub.pivot_table(index='method', columns='slice', values='hitk')
    n = sub.groupby('slice').sessions.max().to_dict()
    show.columns = [f'{c} (n={n[c]})' for c in show.columns]
    lines = [f'# ESW destination recovery ({args.split})', '', f'hit@{args.top_k}, all sessions:', '',
             g._markdown(show), '']
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
