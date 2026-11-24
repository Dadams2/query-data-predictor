from collections import Counter

import numpy as np
import pandas as pd

from query_data_predictor import trivago_log as t
from query_data_predictor.react_ida_gonogo import Atom


def test_filters_map_to_conjunctions_and_sorts_are_dropped():
    atoms, notes = t.map_filters('5 Star|4 Star|Hotel|Motel|Resort|Hostal (ES)|Sort by Price|Car Park|Breakfast Included',
                                 {'Car Park'})
    assert atoms == (Atom('car park', 'eq', '1'), Atom('stars', 'ge', '4'), Atom('type_hotel', 'eq', '1'))
    assert notes == Counter(sort=1, unmapped=1)
    atoms, notes = t.map_filters('5 Star|3 Star|Hotel|House / Apartment|Very Good Rating|Good Rating', set())
    assert atoms == (Atom('rating', 'ge', '2'), Atom('stars', 'ge', '3'))
    assert notes['stars approximated'] == 1 and notes['types from several groups'] == 1
    assert t.map_filters(float('nan'), set()) == ((), Counter())


def test_item_table_reads_nested_ratings_and_type_groups():
    props = pd.Series({'1': '4 Star|Hotel|Good Rating|Satisfactory Rating|Car Park',
                       '2': 'House / Apartment|Excellent Rating|Very Good Rating|Good Rating',
                       '3': 'Motel'})
    df = t.item_table(props, pd.Series({'1': 80.0, '3': 40.0}), ['Car Park'])
    assert list(df.stars.fillna(0)) == [4, 0, 0]
    assert list(df.rating) == [2, 4, 0]
    assert list(df.type_hotel) == [1, 0, 1] and list(df.type_apartment) == [0, 1, 0]
    assert list(df['car park']) == [1, 0, 0] and np.isnan(df.price['2'])


def test_segments_cut_at_city_changes_and_collapse_repeated_states():
    log = pd.DataFrame({
        'session_id': ['s'] * 6, 'user_id': ['u'] * 6, 'step': ['1', '2', '3', '4', '5', '10'],
        'city': ['A'] * 5 + ['B'],
        'action_type': ['search for destination', 'filter selection', 'interaction item image',
                        'filter selection', 'clickout item', 'search for destination'],
        'reference': ['A', 'Car Park', '7', '4 Star', '7', 'B'],
        'current_filters': [np.nan, 'Car Park', 'Car Park', 'Car Park|4 Star|5 Star', 'Car Park|4 Star|5 Star', np.nan],
    })
    segs = t.segments(log, {'Car Park'}, Counter())
    assert [s.city for s in segs] == ['A', 'B']
    assert len(segs[0].states) == 3 and segs[0].states[0] == () and segs[0].clickout == '7'
    assert segs[0].states[-1] == (Atom('car park', 'eq', '1'), Atom('stars', 'ge', '4'))


def test_split_is_a_fixed_hash():
    ids = [f'user{i}' for i in range(2000)]
    dev = [t.split(u) == 'dev' for u in ids]
    assert 0.15 < np.mean(dev) < 0.25
    assert t.split('user7') == t.split('user7')
