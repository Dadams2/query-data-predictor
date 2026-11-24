import gzip
import json
import math
import sqlite3
from urllib.parse import quote_plus

from query_data_predictor.exploration_logs import Atom, annotate
from query_data_predictor.logs_sparc_wikidata import (
    read_cosql, read_sparc, read_wikidata, spider_sql_state, wikidata_streaks)


def _db(root, name):
    d = root / 'database' / name
    d.mkdir(parents=True)
    c = sqlite3.connect(d / f'{name}.sqlite')
    c.execute('CREATE TABLE ship (id INTEGER, name TEXT, class TEXT, tons INTEGER)')
    c.executemany('INSERT INTO ship VALUES (?,?,?,?)',
                  [(1, 'a', 'frigate', 100), (2, 'b', 'frigate', 300), (3, 'c', 'sloop', 50)])
    c.commit()
    c.close()


def test_spider_double_quotes_are_values():
    st = spider_sql_state('SELECT name FROM ship WHERE class = "frigate" AND tons > 200;')
    assert st.atoms == {Atom('class', 'eq', 'frigate'), Atom('tons', 'gt', '200')}
    assert st.tables == {'ship'}


def test_read_sparc(tmp_path):
    _db(tmp_path, 'navy')
    inter = [{'utterance': 'all ships', 'query': 'SELECT * FROM ship'},
             {'utterance': 'frigates', 'query': 'SELECT * FROM ship WHERE class = "frigate"'},
             {'utterance': 'heavy ones', 'query': 'SELECT name FROM ship WHERE class = "frigate" AND tons > 200'},
             {'utterance': 'broken', 'query': 'SELECT FROM WHERE'}]
    (tmp_path / 'train.json').write_text(json.dumps([{
        'database_id': 'navy', 'interaction': inter,
        'final': {'utterance': 'heavy frigates', 'query': inter[2]['query']}}]))
    (s,) = read_sparc(tmp_path)
    assert [st.state.rows for st in s.steps] == [3.0, 2.0, 1.0]  # the unparseable turn is dropped
    assert s.goal['final_question'] == 'heavy frigates' and s.goal['db'] == 'navy'
    df = annotate([s])
    assert list(df.action) == ['start', 'add', 'add', 'stop']
    assert list(df['size'][:3]) == ['small', 'small', 'one']
    assert list(df.sel[1:3]) == ['narrower', 'narrower']
    assert (df.gap == '').all()


def test_read_cosql(tmp_path):
    _db(tmp_path, 'navy')
    turns = [
        dict(turn_index=0, isUser=True, isSql=False, label=['INFORM_SQL'], text='ships?', createdAt=100.0, userID='W1'),
        dict(turn_index=1, isUser=False, isSql=True, rawSql='SELECT * FROM ship', createdAt=130.0, userID='E'),
        dict(turn_index=2, isUser=True, isSql=False, label=['INFORM_SQL'], text='sloops', createdAt=150.0, userID='W1'),
        dict(turn_index=3, isUser=False, isSql=True, rawSql="SELECT * FROM ship WHERE class = 'sloop'",
             createdAt=200.0, userID='E'),
        dict(turn_index=4, isUser=False, isSql=True, rawSql="SELECT * FROM ship WHERE class = 'sloop'",
             createdAt=210.0, userID='E'),
    ]
    (tmp_path / 'cosql_all_info_dialogs.json').write_text(json.dumps({'d1': dict(
        db_id='navy', query_goal='Find sloops', sql="SELECT * FROM ship WHERE class = 'sloop'", turns=turns)}))
    (s,) = read_cosql(tmp_path)
    assert len(s.steps) == 2  # repeated SQL collapsed
    assert s.user and s.user != 'W1'  # hashed
    assert s.goal['goal'] == 'Find sloops'
    assert s.steps[1].task == 'INFORM_SQL'
    df = annotate([s])
    assert list(df.action) == ['start', 'add', 'stop']
    assert df.gap_s.iloc[1] == 70.0 and df.rows.iloc[1] == 1.0


def test_streaks_link_similar_queries_only():
    a = 'SELECT ?x WHERE { ?x wdt:P31 wd:Q5 . ?x wdt:P27 wd:Q142 . ?x wdt:P106 wd:Q36180 }'
    b = a.replace('Q142', 'Q183')
    other = 'SELECT ?y WHERE { ?y wdt:P625 ?c . ?y wdt:P17 wd:Q30 }'
    lines = [(a, 0.0), (other, 5.0), (a, 20.0), (other, 30.0), (a, 1000.0)]
    chains = wikidata_streaks(lines, window=300, threshold=0.9)
    assert [len(c) for c in chains] == [2, 2, 1]  # the last query is outside the window
    assert len(wikidata_streaks([(a, 0.0), (b, 10.0)], threshold=0.9)) == 2  # too different at 0.9
    assert len(wikidata_streaks([(a, 0.0), (b, 10.0)], threshold=0.5)) == 1


def test_read_wikidata(tmp_path):
    q = 'SELECT ?var1 WHERE { ?var1 <http://www.wikidata.org/prop/direct/P31> <http://www.wikidata.org/entity/Q5> . }'
    rows = ['anonymizedQuery\ttimestamp\tsourceCategory\tuser_agent']
    for i in range(4):
        rows.append(f'{quote_plus(q)}\t2017-06-12 00:0{i}:00\torganic\tbrowser')
    rows.append(f'{quote_plus(q)}\t2017-06-12 00:05:00\trobotic\tother')
    f = tmp_path / '2017-06-12_2017-07-09_organic.tsv.gz'
    with gzip.open(f, 'wt') as fh:
        fh.write('\n'.join(rows) + '\n')
    (s,) = read_wikidata(tmp_path)
    assert len(s.steps) == 4
    assert s.steps[0].state.atoms == {Atom('P31', 'eq', 'Q5')}
    assert math.isnan(s.steps[0].state.rows)
    df = annotate([s])
    assert list(df.action) == ['start', 'view', 'view', 'view', 'stop']
    assert list(df.gap[1:4]) == ['<5m'] * 3


def test_wikidata_state_reads_release_syntax():
    from query_data_predictor.logs_sparc_wikidata import wikidata_state
    e, d = '<http://www.wikidata.org/entity/', '<http://www.wikidata.org/prop/direct/'
    q = (f'SELECT ?var1 WHERE {{ ?var1 {d}P31> {e}Q5> ; {d}P27> {e}Q142> . '
         f'OPTIONAL {{ ?var1 {d}P569> ?var2 . }} '
         'SERVICE <http://wikiba.se/ontology#label> { <http://www.bigdata.com/rdf#serviceParam> '
         '<http://wikiba.se/ontology#language> "en" . } '
         'FILTER ( ( ( LANG ( ?var3 ) = "en" ) ) ) . '
         f'?var1 ( {d}P106> / {d}P279> *) {e}Q36180> . '
         'FILTER ( ( ?var2 > "1900" ) ) }')
    st = wikidata_state(q)
    assert st.atoms == {Atom('P31', 'eq', 'Q5'), Atom('P27', 'eq', 'Q142'), Atom('P106', 'eq', 'Q36180'),
                        Atom('P569', 'gt', '1900')}
    assert not st.browse
    assert wikidata_state(f'SELECT ?var1 ?var2 WHERE {{ {e}Q42> ?var1 ?var2 . }}').browse


def test_exploration_logs_main_wires_sparc(tmp_path):
    from query_data_predictor import exploration_logs as e
    import pandas as pd
    _db(tmp_path, 'navy')
    inter = [{'utterance': 'all ships', 'query': 'SELECT * FROM ship'},
             {'utterance': 'frigates', 'query': 'SELECT * FROM ship WHERE class = "frigate"'}]
    (tmp_path / 'train.json').write_text(json.dumps([{
        'database_id': 'navy', 'interaction': inter, 'final': {'utterance': 'frigates', 'query': inter[1]['query']}}]))
    out = tmp_path / 'out'
    assert e.main(['--output', str(out), '--sparc', str(tmp_path)]) == 0
    steps = pd.read_parquet(out / 'steps.parquet')
    assert (steps.user == 'sparc:train:0').all() and not steps.fit_excluded.any()
    goals = pd.read_parquet(out / 'goals.parquet')
    assert goals.goal.tolist() == ['frigates'] and json.loads(goals.meta[0])['final_sql'] == inter[1]['query']
    assert e.main(['--output', str(out), '--sparc', str(tmp_path)]) == 1  # never overwrites
