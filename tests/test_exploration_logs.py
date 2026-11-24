import json

import numpy as np
import pandas as pd

from query_data_predictor import exploration_logs as e
from query_data_predictor import process_model as pm
from query_data_predictor.react_ida_gonogo import Atom


def S(*atoms, tables=('t',), grouping=(), rows=float('nan')):
    return e.State(frozenset(tables), frozenset(atoms), tuple(grouping), rows=rows)


def test_classify_vocabulary():
    a, b = Atom('x', 'eq', '1'), Atom('y', 'gt', '5')
    b2 = Atom('y', 'gt', '7')
    root = S()
    assert e.classify(root, S(a), [root], root) == 'add'
    assert e.classify(S(a, b), S(a), [S(a, b)], S(a, b)) == 'drop'
    assert e.classify(S(a, b), S(a, b2), [S(a, b)], S(a, b)) == 'tune'
    assert e.classify(S(a), S(Atom('x', 'eq', '2')), [S(a)], S(a)) == 'pivot'
    assert e.classify(root, S(a, b), [root], root) == 'jump'
    assert e.classify(S(a), S(a, grouping=('x',)), [S(a)], S(a)) == 'group'
    assert e.classify(S(a), S(a), [S(a)], S(a)) == 'view'
    assert e.classify(S(b), S(a), [S(a), S(a, b), S(b)], S(b)) == 'backtrack'
    assert e.classify(S(a), S(Atom('objid', 'eq', '12'), a), [S(a)], S(a)) == 'lookup'
    other = S(b, tables=('u',))
    assert e.classify(S(a), other, [S(a)], S(a)) == 'restart'
    assert e.classify(other, S(Atom('x', 'eq', '3')), [S(a), other], other) == 'switch'


def test_sql_and_sparql_states():
    st = e.sql_state("SELECT ra, dec FROM PhotoObj WHERE ra BETWEEN 1 AND 2 AND type = 3 AND z > 0.5 GROUP BY type")
    assert st.tables == {'photoobj'}
    assert {(x.field, x.op) for x in st.atoms} == {('ra', 'between'), ('type', 'eq'), ('z', 'gt')}
    assert st.grouping == ('type',)
    q = 'SELECT ?x WHERE { ?x wdt:P31 wd:Q5 . ?x wdt:P569 ?b . FILTER(?b > 1900) }'
    sp = e.sparql_state(q)
    assert Atom('P31', 'eq', 'Q5') in sp.atoms and Atom('P569', 'gt', '1900') in sp.atoms
    assert e.sparql_state('SELECT ?p WHERE { wd:Q42 ?p ?o }').browse



def test_sparql_query_state_reads_real_sparql():
    q = ('SELECT DISTINCT ?m ?n WHERE { ?m (wdt:P31|wdt:P122)/wdt:P279* wd:Q7269 ; wdt:P1366 wd:Q38 . '
         '?m <http://schema.org/name> ?n . }')
    st = e.sparql_query_state(q)
    assert Atom('P1366', 'eq', 'Q38') in st.atoms
    assert not st.browse
    assert Atom('P1366', 'eq', 'Q38') not in e.sparql_state(q).atoms  # the v2 reader misses it
    q = ('SELECT ?x ?l WHERE { ?x wdt:P31 wd:Q5 . OPTIONAL { ?x wdt:P27 wd:Q142 . } '
         'SERVICE wikibase:label { bd:serviceParam wikibase:language "en" . } '
         'FILTER( ?b > 1900 ) ?x wdt:P569 ?b . }')
    st = e.sparql_query_state(q)
    assert {Atom('P31', 'eq', 'Q5'), Atom('P27', 'eq', 'Q142'), Atom('P569', 'gt', '1900')} <= st.atoms


def test_read_esw_parser(tmp_path):
    q = ('SELECT ?m WHERE { ?m (wdt:P31|wdt:P122)/wdt:P279* wd:Q7269 ; wdt:P1366 wd:Q38 . }')
    d = tmp_path / '2021' / 'workflows_executed' / 'topic'
    d.mkdir(parents=True)
    (d / 'w.json').write_text(json.dumps(dict(name='w1', worker='u1', search_workflow={'1': [
        dict(query=q, execution=dict(execution_output=[1, 2]))]})))
    (s,) = e.read_esw(tmp_path)
    assert Atom('P1366', 'eq', 'Q38') in s.steps[0].state.atoms and s.steps[0].state.rows == 2.0
    (s,) = e.read_esw(tmp_path, e.sparql_state)
    assert Atom('P1366', 'eq', 'Q38') not in s.steps[0].state.atoms

def test_annotate_progress_and_stop():
    a, b = Atom('x', 'eq', '1'), Atom('y', 'eq', '2')
    raw = e.RawSession('d', 's', 'u', [e.RawStep(S(rows=100), 0), e.RawStep(S(a, rows=10), 5),
                                       e.RawStep(S(a, b, rows=0), 100)])
    df = e.annotate([raw])
    assert df.action.tolist() == ['start', 'add', 'add', 'stop']
    assert df.progress.tolist()[1:3] == ['closer', 'closer']
    assert df['size'].tolist()[:3] == ['small', 'small', 'empty']
    assert df.sel.tolist()[1:3] == ['narrower', 'narrower']
    assert df.gap.tolist()[1:3] == ['<10s', '<5m']


def _toy_steps(n=60, seed=0):
    """Two kinds of sessions: tuners (tune, tune, ...) and navigators (add, add, ...)."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        kind = 'tune' if i % 2 else 'add'
        length = int(rng.integers(3, 8))
        rows.append(dict(dataset='toy', session=str(i), user=str(i), step=0, action='start', size='medium',
                         sel='', gap='', progress='', unusual=''))
        for t in range(1, length):
            rows.append(dict(dataset='toy', session=str(i), user=str(i), step=t, action=kind, size='small',
                             sel='narrower', gap='<1m', progress='closer' if kind == 'add' else 'same', unusual=''))
        rows.append(dict(dataset='toy', session=str(i), user=str(i), step=length, action='stop', size='',
                         sel='', gap='', progress='', unusual=''))
    return pd.DataFrame(rows)


def test_process_model_separates_strategies():
    steps = _toy_steps()
    seqs = pm.sequences(steps, ['toy'])
    m = pm.ProcessModel(1, 1, channels=['progress'], strategies=2, seed=1)
    m.fit(seqs)
    post = np.array([m.strategy_posterior(s) for s in seqs])
    kinds = np.array([int(s.session) % 2 for s in seqs])
    agree = (post.argmax(1) == kinds).mean()
    assert max(agree, 1 - agree) == 1.0
    markov = pm.Markov(seqs, conditioned=True)
    assert m.loglik(seqs, channels=[]) > markov.loglik(seqs)  # the strategy explains the whole session
    m.set_environment(seqs)
    sim = m.sample(0, np.random.default_rng(0))
    assert sim.action.iloc[0] == 'start' and sim.action.iloc[-1] == 'stop'


def test_semimarkov_length_per_strategy():
    """Two kinds of session that differ only in length: the semi-Markov model fits a length per
    strategy, separates them, and samples lengths like theirs."""
    rng = np.random.default_rng(0)
    view, stop = pm.ACT['view'], pm.STOP
    seqs = []
    for i in range(200):
        n = int(rng.integers(2, 5)) if i % 2 else int(rng.integers(30, 40))
        act = np.r_[-1, np.full(n - 1, view), stop]
        prev = np.r_[pm.ACT['start'], act[:-1]]
        prev[1] = pm.ACT['start']
        seqs.append(pm.Seq(0, str(i), str(i), act, np.full(len(act), len(pm.SIZE_IN) - 1), prev, {}))
    m = pm.ProcessModel(1, 1, channels=[], strategies=2, seed=0, length_model='semimarkov',
                        length_family='lognormal')
    m.fit(seqs)
    post = np.array([m.strategy_posterior(s) for s in seqs])
    kinds = np.arange(len(seqs)) % 2
    agree = (post.argmax(1) == kinds).mean()
    assert max(agree, 1 - agree) == 1.0
    geo = pm.ProcessModel(1, 1, channels=[], strategies=2, seed=0)
    geo.fit(seqs)
    assert m.loglik(seqs) > geo.loglik(seqs)
    assert np.allclose(m.act[..., stop], 0)
    m2 = pm.ProcessModel.from_json(json.loads(json.dumps(m.to_json(['toy']))))
    assert np.isclose(m2.loglik(seqs), m.loglik(seqs))
    m2.env = np.full((1, len(pm.SIZE_IN), len(pm.ACTIONS), len(pm.SIZE_IN)), 1 / len(pm.SIZE_IN))
    m2.env_first = np.full((1, len(pm.SIZE_IN)), 1 / len(pm.SIZE_IN))
    lengths = [len(m2.sample(0, rng)) - 1 for _ in range(400)]
    assert np.median(lengths) > 4 and np.percentile(lengths, 25) < 6
