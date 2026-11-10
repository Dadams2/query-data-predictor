import pytest

from query_data_predictor import sqlshare as s
from query_data_predictor.sqlshare import Pred, Query, Unreadable

SEP = '\r\n\n\n' + '_' * 40 + '\n\n\r\n'


def test_split_on_the_release_delimiter():
    text = 'select 1' + SEP + 'select *\nfrom [a].[b]' + SEP
    assert s.split(text) == ['select 1', 'select *\nfrom [a].[b]']


def test_predicates_views_and_like():
    views = {'[u1].[v]': ('[u1].[t]', (Pred('kind', 'eq', 'x'),))}
    user, table, preds, grouping = s.read_select(
        "SELECT name, count(*) FROM [u1].[v] WHERE 3 < depth AND (name LIKE '%abc%') "
        "AND site <> 'b' GROUP BY name", views)
    assert user == 'u1' and table == '[u1].[t]' and grouping == ('name',)
    assert preds == (Pred('depth', 'gt', '3'), Pred('kind', 'eq', 'x'), Pred('name', 'contains', 'abc'),
                     Pred('site', 'ne', 'b'))


def test_views_from_the_view_script():
    text = "CREATE VIEW [u1].[v] AS SELECT * FROM [u1].[t] WHERE a = 1" + SEP + \
           "create view [u1].[w] as select * from [u1].[v] where b > 2" + SEP
    views = s.read_views(text)
    _, table, preds, _ = s.read_select('select * from [u1].[w]', views)
    assert table == '[u1].[t]' and preds == (Pred('a', 'eq', '1'), Pred('b', 'gt', '2'))


@pytest.mark.parametrize('sql,reason', [
    ('select * from [u].[a] join [u].[b] on a.x = b.x', 'join'),
    ("select * from [u].[a] where x = 1 or y = 2", 'disjunction'),
    ('select * from [u].[a] where x in (select y from [u].[b])', 'subquery'),
    ('select * from [u].[a] union select * from [u].[b]', 'set operation'),
    ('drop table [u].[a]', 'not a select'),
    ('select * from [u].[a] where x = y', 'unsupported predicate'),
])
def test_unreadable_statements_are_counted_by_reason(sql, reason):
    with pytest.raises(Unreadable) as e:
        s.read_select(sql)
    assert e.value.reason == reason


def test_table_masks_follow_sql_server_comparisons():
    import pandas as pd
    from query_data_predictor.react_ida_gonogo import Atom
    df = pd.DataFrame({'Kind': ['Dead ', 'live', None, 'dead', 'x'], 'Depth': [1.0, 5.0, None, 7.0, 2.0]})
    p = s.TableProject(0, df)
    assert p.mask_atom(Atom('kind', 'eq', 'DEAD')).tolist() == [True, False, False, True, False]
    assert p.mask_atom(Atom('kind', 'ne', 'dead')).tolist() == [False, True, False, False, True]  # NULL is not <>
    assert p.mask_atom(Atom('depth', 'gt', '3')).tolist() == [False, True, False, True, False]
    assert p.mask_atom(Atom('kind', 'like', 'd%')).tolist() == [True, False, False, True, False]
    with pytest.raises(KeyError):
        p.mask_atom(Atom('missing', 'eq', '1'))


def test_replayed_steps_collapse_repeats_and_record_the_parent(tmp_path):
    root = tmp_path / 'r'
    (root / 'data' / '7').mkdir(parents=True)
    rows = '\n'.join(f'{i},{"ab"[i % 2]},{i % 3}' for i in range(30))
    (root / 'data' / '7' / 'table_t.csv').write_text('id,kind,grp\n' + rows + '\n')
    stmts = ['select * from [7].[t.csv]', 'select id from [7].[t.csv]', "select * from [7].[t.csv] where kind = 'a'",
             "select * from [7].[t.csv] where kind = 'a' and grp = 1", "select * from [7].[t.csv] where kind = 'a' and grp = 1"]
    (root / 'queries.txt').write_text(SEP.join(stmts) + SEP)
    (root / 'view_script.txt').write_text('')
    projects, sess, drops, meta = s.replay(root)
    assert meta["n_sessions"] == 1, meta
    steps = sess[0].steps
    assert len(steps) == 3  # the repeated statements are one state each
    assert [len(x.filters) for x in steps] == [0, 1, 2]
    assert steps[2].parent_filters == steps[1].filters and steps[2].field == 'grp'


def test_sessions_split_on_user_or_table_and_qualify():
    a, b = Pred('a', 'eq', '1'), Pred('b', 'eq', '2')
    qs = [Query(0, 'u', 't', ()), Query(1, 'u', 't', (a,)), Query(2, 'u', 't', (a, b)),
          Query(3, 'u', 'v', (a,)), Query(4, 'w', 'v', (a,))]
    ss = s.sessions(qs)
    assert [len(x.queries) for x in ss] == [3, 1, 1]
    assert s.qualifies(ss[0]) and not s.qualifies(ss[1])
    # An endpoint already reached at the first statement gives nothing to predict.
    assert not s.qualifies(s.Session('u', 't', [Query(0, 'u', 't', (a,)), Query(1, 'u', 't', ()),
                                                 Query(2, 'u', 't', (a,))]))


def test_a_timestamped_session_boundary_splits_a_run_on_one_table():
    qs = [Query(0, 'u', '[u].[t]', (), (), 0), Query(1, 'u', '[u].[t]', (), (), 0),
          Query(2, 'u', '[u].[t]', (), (), 1)]
    assert [len(x.queries) for x in s.sessions(qs)] == [2, 1]
