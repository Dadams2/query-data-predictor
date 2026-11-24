"""Readers for the OLAP and Tableau exploration logs, on tiny hand-made fixtures."""
import json

import pandas as pd
import pytest

from query_data_predictor import logs_analysis as la
from query_data_predictor.exploration_logs import Atom, annotate


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding='utf-8')


TOUT = '[Sexe].[Sexe_Hierarchie].[Tout]'
SEXE = '[Sexe].[Sexe_Hierarchie].[Sexe]'
AGE = '[Age].[Age_H].[Tranche]'


@pytest.fixture
def dopan(tmp_path):
    # unpacked the way download_dopan.sh does it: <dir>/raw/<snapshot>/data/...
    root = tmp_path / 'dopan' / 'raw' / 'IM-OLAP-Sessions-abc'
    sid = 'student01--2016-09-20--14-38'

    def q(i, groups, sel, measure='[Measures].[N]'):
        return dict(id=i, original_id=100 + i, mdx='select ...', cubeName='CubeA', measures=[measure],
                    groupBySet=groups, selection=sel)
    queries = [
        q(0, [TOUT, AGE], []),
        q(1, [SEXE, AGE], []),                                   # drill down: group
        q(2, [SEXE, AGE], [], measure='[Measures].[M]'),         # measure change: view
        q(3, [SEXE, AGE], [{'level': SEXE, 'value': 'Femmes'}]),  # slice: add
        q(4, [SEXE, AGE], [{'level': SEXE, 'value': 'Hommes'}, {'level': SEXE, 'value': 'Femmes'}]),  # pivot
    ]
    _write(root / la.DOPAN / f'{sid}.log.json', json.dumps(dict(user='student01', id=f'{sid}.log', len=5,
                                                                queries=queries)))
    raw = [dict(id=100 + i, query='select ...', datetime=f'2016-09-20 14:38:{10 * i:02d},500', duration=5)
           for i in range(5)]
    _write(root / 'data/logs/dopan/json/student01_2016-09-20_14-38.json',
           json.dumps(dict(user=dict(id='student01', name='X', group='g'), cube='Cube A', title='Un objectif',
                           comment=None, queries=raw)))
    lab = root / 'data/labels/dopan'
    head = ';qid;NoC;salimLabel;iandryLabel\n'
    _write(lab / 'metricScoresWithSalimAndIandryLabels.csv',
           head + ''.join(f'{i};{sid}.log-{i};{[4, 8, 8, 2, 4][i]};1;NA\n' for i in range(5)))
    _write(lab / 'agreedMetricsWithLabels.csv', 'qid;label\n' + f'{sid}.log-3;1\n{sid}.log-4;0\n')
    _write(lab / 'sessionFocusLabels.csv', f'Exploration;Expertise ABCD;Expertise ABC\r{sid}.log;B;C\r')
    _write(lab / 'skillScorePerExploration.csv', f'Exploration;Expertise;Focus\n{sid}.log;B;0,5\n')
    return tmp_path / 'dopan'


def test_read_dopan(dopan):
    [s] = la.read_dopan(dopan)
    assert (s.dataset, s.session, s.user, len(s.steps)) == ('dopan', 'student01--2016-09-20--14-38', 'student01', 5)
    st = s.steps[4].state
    assert st.tables == frozenset({'CubeA'})
    assert st.atoms == frozenset({Atom('Sexe.Sexe_Hierarchie.Sexe', 'in', 'Femmes,Hommes')})
    assert st.grouping == ('Age.Age_H.Tranche', 'Sexe.Sexe_Hierarchie.Sexe')
    assert s.steps[0].state.grouping == ('Age.Age_H.Tranche',)  # the top level is not grouping
    assert [x.state.rows for x in s.steps] == [4, 8, 8, 2, 4]
    assert [x.task for x in s.steps] == ['', '', '', 'focused', 'unfocused']
    df = annotate([s])
    assert df.action.tolist() == ['start', 'group', 'view', 'add', 'pivot', 'stop']
    assert df.gap.tolist()[1:5] == ['<1m'] * 4
    assert df['size'].tolist()[:5] == ['small'] * 5
    assert df.sel.tolist()[1:5] == ['wider', 'same', 'narrower', 'wider']


def test_dopan_goals_and_labels(dopan):
    g = la.dopan_goals(dopan).iloc[0]
    assert (g.goal, g.cube, g.expertise_abcd, g.expertise_abc, g.focus_score) == ('Un objectif', 'Cube A', 'B', 'C', 0.5)
    assert 'X' not in g.to_dict().values()  # the analyst's name is not carried over
    lab = la.dopan_query_labels(dopan)
    assert lab.agreed.tolist() == ['', '', '', '1', '0']
    assert lab.iandry.tolist() == ['NA'] * 5


IPUMS_LOG = '''Date: 23-05-2014-04-30-00
Representative Query: query 2
Time for designing the session: 1000 ms
ID question: 7
#0
AVGINCTOT
RACE.ALLRACE,YEAR.YEAR,SEX.ALLSEX
NONE
#1
AVGINCTOT
RACE.ALLRACE,YEAR.YEAR,SEX.SEX
NONE
#2
AVGINCTOT
RACE.ALLRACE,YEAR.YEAR,SEX.SEX
SEX.SEX="Female",OCCUPATION.CATEGORY="MANAGEMENT, PROFESSIONAL"
#3
SUMINCTOT
RACE.ALLRACE,YEAR.YEAR,SEX.SEX
SEX.SEX="Female",SEX.SEX="Male",OCCUPATION.CATEGORY="MANAGEMENT, PROFESSIONAL"
#endSession
Date: 23-05-2014-05-00-00
NbClickReco: 3
NbClickSummary: 1
Time for designing the session: 500 ms
ID question: 9
#0
AVGCOSTGAS
CITY.ALLCITY,YEAR.ALLYEAR
NONE
#endSession
'''


@pytest.fixture
def ipums(tmp_path):
    _write(tmp_path / la.IPUMS / 'COURSE' / '1_123_23-05-2014-04-24-59_NAME.txt', IPUMS_LOG)
    return tmp_path


def test_read_ipums(ipums):
    s, t = la.read_ipums(ipums)
    assert s.session == 'COURSE/1_123_23-05-2014-04-24-59#0' and s.user == 'COURSE/1_123'
    assert 'NAME' not in s.session + t.session
    assert s.steps[0].state.grouping == ('YEAR.YEAR',)
    assert s.steps[2].state.atoms == frozenset({Atom('SEX.SEX', 'eq', 'Female'),
                                                Atom('OCCUPATION.CATEGORY', 'eq', 'MANAGEMENT, PROFESSIONAL')})
    assert [x.task for x in s.steps] == ['', 'representative', '', '']
    assert len(t.steps) == 1 and t.steps[0].task == ''
    df = annotate([s])
    assert df.action.tolist() == ['start', 'group', 'jump', 'pivot', 'stop']
    assert (df['size'] == '').all() and (df.gap == '').all()


def test_ipums_goals(ipums):
    g = la.ipums_goals(ipums)
    assert g.question_id.tolist() == ['7', '9']
    assert g.representative_step.tolist() == [1, -1]
    assert json.loads(g.representative_query[0])[1] == 'RACE.ALLRACE,YEAR.YEAR,SEX.SEX'
    assert g.n_click_reco.tolist() == ['', '3']


def _row(seq, kind, raw, sheet, dm, enc, t):
    return dict(dataset='birdstrikes1', userid='01', task='t4', timestamp=str(pd.Timestamp('2017-11-30 13:00:00') + pd.Timedelta(seconds=t)),
                sheet=sheet, seqId=str(seq), interactionType=kind, interactionTypeRaw=raw,
                dataManipulation=json.dumps(dm), encodings=json.dumps(enc), state='[]', rawState='[]')


@pytest.fixture
def tableau(tmp_path):
    agg = {'type': 'aggregation', 'colName': 'dam', 'func': 'sum', 'colType': 'measure'}
    year = {'type': 'group', 'colName': 'date', 'func': 'year', 'colType': 'dimension-temporal'}
    filt = {'type': 'filter', 'colName': 'sky', 'func': 'filter', 'colType': 'dimension-other'}
    qf = dict(filt, quickFilter={'colName': 'sky', 'filterType': 'categorical', 'params': [
        {'domainTables': [{'label': 'Null'}, {'isSelected': True, 'label': 'Clear'}, {'label': 'Overcast'}]}]})
    x = {'descriptor': 'a', 'encodingType': 'xField', 'colName': 'date'}
    y = {'descriptor': 'a', 'encodingType': 'yField', 'colName': 'dam'}
    rows = [
        _row(0, 'worksheet-add', 'tabui:new-worksheet-ui', 'Sheet 1', [], [], 0),
        _row(1, 'shelf-add', 'tabui:drop-ui', 'Sheet 1', [agg], [y], 5),             # measure: view
        _row(2, 'shelf-add', 'tabui:drop-ui', 'Sheet 1', [agg, year], [x, y], 20),   # dimension: group
        _row(3, 'shelf-add', 'tabui:drop-ui', 'Sheet 1', [agg, year, filt], [x, y], 30),  # filter: add
        _row(4, 'analysis-filter', 'tabui:edit-filter-ui', 'Sheet 1', [agg, year, filt], [x, y], 40),  # pivot
        _row(5, 'analysis-filter', 'tabdoc:categorical-quick-filter-edit', 'Sheet 1', [agg, year, qf], [x, y], 45),
        _row(6, 'analysis-filter', 'tabdoc:pane-pan', 'Sheet 1', [agg, year, qf], [x, y], 50),  # view
        _row(7, 'worksheet-add', 'tabui:new-worksheet-ui', 'Sheet 2', [], [], 400),
        _row(8, 'navigate', 'tabui:navigate', 'Sheet 1', [agg, year, qf], [x, y], 410),  # back to Sheet 1
    ]
    code = tmp_path / 'code'
    cols = ['dataset', 'userid', 'task', 'timestamp', 'sheet', 'seqId', 'interactionType', 'interactionTypeRaw',
            'dataManipulation', 'encodings', 'state', 'rawState']
    code.mkdir()
    pd.DataFrame(rows, columns=cols).iloc[::-1].to_csv(code / 'master_file.csv', sep='|', index=False)
    _write(code / 'task_answers.csv', 'dataset,task,userid,finishedTask,answerType\nbirdstrikes1,t4,01,True,1\n')
    _write(code / 'answer_types.csv', 'dataset|task|answer|answerType|answerCorrect|answerThoroughness\n'
           'birdstrikes1|t4|Clear sky has most strikes|1|True|2\n')
    _write(code / 'prompt_states.json', json.dumps({'birdstrikes1': {'t4': {'1': [['sky', 'precip']]}}}))
    _write(code / 'user_task_subtask_info_withtiming.csv',
           'dataset,task,trimmedTaskDuration,userid\nbirdstrikes1,t4,410.5,01\n')
    return tmp_path


def test_read_tableau(tableau):
    [s] = la.read_tableau(tableau)
    assert (s.session, s.user) == ('birdstrikes1/01/t4', 'birdstrikes1/01')
    assert s.steps[2].state.grouping == ('year(date)',)
    assert s.steps[3].state.atoms == frozenset({Atom('sky', 'filter', 'v0')})
    assert s.steps[4].state.atoms == frozenset({Atom('sky', 'filter', 'v1')})
    assert s.steps[5].state.atoms == frozenset({Atom('sky', 'eq', 'Clear')})
    assert all(x.task == 't4' for x in s.steps)
    df = annotate([s])
    assert df.action.tolist() == ['start', 'view', 'group', 'add', 'pivot', 'pivot', 'view', 'restart', 'backtrack',
                                  'stop']
    assert df.gap.tolist()[1:3] == ['<10s', '<1m'] and df.gap[7] == 'long'


def test_tableau_goals(tableau):
    g = la.tableau_goals(tableau).iloc[0]
    assert (g.task, g.open_ended, g.finished, g.answer, g.answer_correct, g.duration_s) == \
        ('t4', True, True, 'Clear sky has most strikes', True, 410.5)
    assert json.loads(g.goal_attribute_sets) == {'1': [['sky', 'precip']]}


def test_main_writes_outputs_and_refuses_overwrite(dopan, ipums, tableau, tmp_path):
    out = tmp_path / 'out'
    assert la.main(['--output', str(out), '--dopan', str(dopan), '--ipums', str(ipums), '--tableau', str(tableau)]) == 0
    steps = pd.read_parquet(out / 'steps.parquet')
    assert set(steps.dataset) == {'dopan', 'ipums', 'tableau'}
    assert list(steps.columns) == ['dataset', 'session', 'user', 'step', 'action', 'size', 'sel', 'gap', 'progress',
                                   'unusual_value', 'rows', 'gap_s', 'distance', 'n_atoms', 'task', 'unusual']
    goals = pd.read_parquet(out / 'goals.parquet')
    assert len(goals) == 4 and list(goals.columns) == ['dataset', 'session', 'user', 'goal', 'meta']
    summary = json.loads((out / 'summary.json').read_text())
    assert summary['ipums']['sessions'] == 2 and summary['dopan']['annotation_coverage']['size'] == 1.0
    assert 'user-A' in (out / 'examples.md').read_text()
    assert la.main(['--output', str(out), '--ipums', str(ipums)]) == 1


def test_root_errors_without_data(tmp_path):
    with pytest.raises(FileNotFoundError):
        la.read_dopan(tmp_path)
