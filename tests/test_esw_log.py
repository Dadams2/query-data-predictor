import json

from query_data_predictor import esw_log as e
from query_data_predictor.react_ida_gonogo import Atom


def test_graph_patterns_become_atoms_and_label_triples_are_dropped():
    q = ('PREFIX wd: <http://www.wikidata.org/entity/>\n#comment\n'
         'SELECT ?x ?n WHERE { ?x wdt:P31 wd:Q5 ; wdt:P27 ?c ; sc:name ?n . wd:Q38 wdt:P36 ?cap . '
         'FILTER(?c = wd:Q38) FILTER(LANG(?n) = "en") } GROUP BY ?x LIMIT 10')
    assert set(e.atoms(q)) == {Atom('wdt:P31', 'eq', 'wd:Q5'), Atom('wdt:P27?', 'exists', ''),
                               Atom('wdt:P36^', 'eq', 'wd:Q38'), Atom('filter', 'eq', '( ?v0 = wd:Q38 )')}
    assert e.atoms('SELECT ?p WHERE { wd:Q1 ?p ?o . }') == (Atom('describe', 'eq', 'wd:Q1'),)
    assert e.atoms('SELECT (COUNT(*) AS ?n) WHERE { ?p (wdt:P31|wdt:P122)/wdt:P279* wd:Q7269 . }') == \
        (Atom('(wdt:P31|wdt:P122)/wdt:P279*', 'eq', 'wd:Q7269'),)
    assert e.atoms('SELECT ?x WHERE { VALUES ?x { wd:Q2 wd:Q1 } ?x a wd:Q5 }') == \
        (Atom('rdf:type', 'eq', 'wd:Q5'), Atom('values', 'in', 'wd:Q1 wd:Q2'))


def test_results_and_gold_are_read_as_wikidata_items():
    out = [[['x', 'http://www.wikidata.org/entity/Q5'], ['n', 'human']],
           [['p', 'http://www.wikidata.org/prop/direct/P31'], ['c', '3']]]
    assert e.result_items(out) == {'wd:Q5', 'wdt:P31'}
    assert e.gold_items({'type': 'referred', 'check': 'value', 'values': [
        {'refers_to': 'http://www.wikidata.org/entity/Q16', 'value': '16'}]}) == {'wd:Q16'}
    assert e.gold_items({'type': 'single', 'check': 'ask', 'values': [{'value': 'true'}]}) is None


def _workflow(root, worker, queries):
    d = root / '2022' / 'workflows_executed' / worker
    d.mkdir(parents=True)
    steps = {'1': [{'query': q, 'execution': {'execution_output': [[['x', f'http://www.wikidata.org/entity/{i}']
                                                                      for i in items]] if items else [],
                                              'execution_error': None, 'execution_timestamp': '1'}}
                   for q, items in queries]}
    (d / f'{worker}.json').write_text(json.dumps(dict(name=worker, topic='T ("x")', worker=worker,
                                                      search_workflow=steps)))


def test_replay_builds_sessions_ending_at_the_gold_with_leave_worker_out_atoms(tmp_path, monkeypatch):
    (tmp_path / '2022' / 'ground_truths').mkdir(parents=True)
    (tmp_path / '2022' / 'ground_truths' / 'w.json').write_text(json.dumps(dict(
        description='Workflow\'s name: T ("x")', results={'1': {'type': 'set', 'check': 'uri', 'values': [
            {'uri': 'http://www.wikidata.org/entity/Q1'}, {'uri': 'http://www.wikidata.org/entity/Q2'}]}})))
    qs = [('SELECT ?x WHERE { wd:Q9 ?p ?x }', ['Q7', 'Q8']), ('SELECT ?x WHERE { ?x wdt:P31 wd:Q5 }', ['Q1', 'Q2', 'Q3']),
          ('SELECT ?x WHERE { ?x wdt:P31 wd:Q5 ; wdt:P17 wd:Q38 }', ['Q1', 'Q2'])]
    monkeypatch.setattr(e, 'split', lambda w: 'dev')
    _workflow(tmp_path, 'a', qs)
    _workflow(tmp_path, 'b', [('SELECT ?x WHERE { ?x wdt:P279 wd:Q5 }', ['Q4'])] + qs[1:])
    projects, sessions, labels, meta, info = e.replay(tmp_path, 'dev', min_steps=3)
    assert meta['n_sessions'] == 2
    sa = next(s for s in sessions if info[s.session_id]['worker'] == 'a')
    lab = labels[sa.session_id]
    assert lab.arrival == 2 and lab.mask.sum() == 2
    p = projects[sa.project_id]
    # worker b never used `wd:Q9 ?p ?x`, so a's first query is not in a's vocabulary
    assert Atom('describe', 'eq', 'wd:Q9') not in p.vocabulary
    assert p.mask_atom(Atom('wdt:P279', 'eq', 'wd:Q5')).sum() == 1
    assert p.n == projects[1 - sa.project_id].n  # one row space per topic, so crowds compare
