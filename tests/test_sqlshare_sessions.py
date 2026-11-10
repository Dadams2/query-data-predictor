import pandas as pd

from query_data_predictor import sqlshare_sessions as ss


def _log(rows):
    return pd.DataFrame(rows, columns=['lai_id', 'user', 'time_start']).assign(
        time_start=lambda d: pd.to_datetime(d.time_start))


def test_sessions_break_after_thirty_idle_minutes_per_user():
    d = ss.sessionize(_log([
        (1, 'a', '2014-01-01 10:00'), (2, 'a', '2014-01-01 10:29'), (3, 'a', '2014-01-01 11:00'),
        (4, 'b', '2014-01-01 10:10'), (5, 'a', '2014-01-01 11:30'),
    ]))
    by_id = d.set_index('lai_id')
    assert by_id.session_id[1] == by_id.session_id[2] != by_id.session_id[3] == by_id.session_id[5]
    assert by_id.session_id[4] not in set(by_id.session_id[[1, 3]])
    assert list(by_id.local_rank[[1, 2, 3, 5]]) == [1, 2, 1, 2]
    assert by_id.gap_s[2] == 29 * 60 and pd.isna(by_id.gap_s[1])


def test_schema_names_align_with_the_release_and_emails_never_survive():
    log = pd.DataFrame({
        'lai_id': [1, 2, 3],
        'time_start': pd.to_datetime(['2014-01-01 10:00', '2014-01-01 10:01', '2014-01-01 10:02']),
        'statement': ['SELECT * FROM [me@uw.edu].[t] WHERE x = 1',
                      'select *  from [ME@uw.edu].[t] where x = 1',
                      'SELECT * FROM [other@uw.edu].[u]'],
    })
    release = ['SELECT * FROM [412].[t] WHERE x = 1', 'select * from [412].[t] where x = 1']
    index, ids, counts = ss.match_release(log, release)
    assert index[0] == 0 and index[1] == 1 and pd.isna(index[2])
    assert ids == {'me@uw.edu': '412'} and counts['matched'] == 2
    assert ss.rename(log.statement[0], ids) == 'SELECT * FROM [412].[t] WHERE x = 1'
    out = ss.rename(log.statement[2], ids)
    assert '@' not in out and out.startswith('SELECT * FROM [x')
