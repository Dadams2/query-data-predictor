import math

import numpy as np
import pytest

from query_data_predictor import react_ida_gonogo as g, react_ida_recognition as r
from query_data_predictor.react_ida_gonogo import Atom
from query_data_predictor.recognition_core import (Event, Recogniser, Space, as_state, brute_force_log_z,
                                                   delta_table, event_log_prob, fit_beta, log_likelihood)
from test_react_ida_gonogo import _write_repo

VOCAB = [Atom(f, 'eq', v) for f in ('a', 'b', 'c') for v in ('1', '2', '3')]
SPACE = Space.from_atoms(VOCAB)


def _random_event(rng):
    fields = ['a', 'b', 'c', 'd']  # 'd' is outside the vocabulary
    state = tuple(Atom(f, 'eq', str(rng.integers(1, 5))) for f in fields if rng.random() < 0.5)
    grouping = rng.choice(fields + [None])
    goal = tuple(Atom(f, 'eq', str(rng.integers(1, 5))) for f in fields if rng.random() < 0.6)
    return Event(state, grouping, 'filter', state, None), goal


@pytest.mark.parametrize('beta', [0.0, 1.0, 3.87])
def test_closed_form_normaliser_matches_enumeration(beta):
    rng = np.random.default_rng(0)
    for _ in range(300):
        event, goal = _random_event(rng)
        table = delta_table(as_state(event.before), event.grouping, as_state(goal), SPACE)
        logits = np.array([-beta * d for d, _ in table])
        counts = np.array([c for _, c in table], dtype=float)
        log_z = logits.max() + math.log(float((counts * np.exp(logits - logits.max())).sum()))
        assert log_z == pytest.approx(brute_force_log_z(event, as_state(goal), VOCAB, beta), abs=1e-9)


def test_goal_directed_moves_favour_the_true_goal_and_beta_is_recovered():
    goal = (Atom('a', 'eq', '1'), Atom('b', 'eq', '2'))
    steps = [Event((), None, 'filter', (Atom('a', 'eq', '1'),), None),
             Event((Atom('a', 'eq', '1'),), None, 'group', (Atom('a', 'eq', '1'),), 'b'),
             Event((Atom('a', 'eq', '1'),), 'b', 'filter', goal, None)]
    other = (Atom('a', 'eq', '1'), Atom('c', 'eq', '3'))
    assert log_likelihood(steps, goal, SPACE, 3.0) > log_likelihood(steps, other, SPACE, 3.0)
    post = Recogniser(SPACE, 3.0).posterior([goal, other], steps)
    assert post[0] > post[1]
    # Only best moves push the fitted beta to the upper bound (grouping is a half step, so not
    # the best move); a wrong move brings it down.
    best = [steps[0], Event((Atom('a', 'eq', '1'),), None, 'filter', goal, None)]
    assert fit_beta([(best, goal)], SPACE) > 20
    noisy = best + [Event(goal, None, 'filter', goal[:1] + (Atom('b', 'eq', '3'),), None)]
    assert fit_beta([(noisy, goal)], SPACE) < 20


def test_recogniser_incremental_equals_from_scratch():
    goal = (Atom('a', 'eq', '1'), Atom('b', 'eq', '2'))
    goals = [goal, (Atom('c', 'eq', '1'),), (Atom('a', 'eq', '2'),)]
    steps = [Event((), None, 'filter', (Atom('a', 'eq', '1'),), None),
             Event((Atom('a', 'eq', '1'),), None, 'filter', goal, None)]
    rec = Recogniser(SPACE, 2.0)
    rec.posterior(goals, steps[:1])
    np.testing.assert_allclose(rec.posterior(goals, steps), Recogniser(SPACE, 2.0).posterior(goals, steps))


def test_react_recognition_sees_only_the_prefix_and_beta_leaves_the_user_out(tmp_path, monkeypatch):
    projects, sessions = g.load(_write_repo(tmp_path))
    seen = []
    real_fit = r.fit_beta

    def spy(train, space_of):
        seen.append(len(train))
        return real_fit(train, space_of)

    monkeypatch.setattr(r, 'fit_beta', spy)
    betas = r.prepare(projects, sessions)
    labelled_users = {s.user_id for s in sessions if g.label(s, projects[s.project_id].n) is not None}
    assert set(betas) == labelled_users
    # Each fit uses only the other users' sessions.
    n_by_user = {u: sum(1 for s in sessions if s.user_id != u and g.label(s, projects[1].n) is not None
                        and r.events(s.steps)) for u in labelled_users}
    assert sorted(seen) == sorted(n_by_user.values())
    s = next(x for x in sessions if x.session_id == 1)
    altered = [g.Step('filter', 'ip_dst', (), (), np.zeros(projects[1].n, dtype=bool))] * 3
    for name in r.NEW_METHODS:
        for L in range(len(s.steps) + 1):
            a = g.METHODS[name](g.Context(projects[1], s.steps[:L], [], np.random.default_rng(0), None, 1), 5)
            b = g.METHODS[name](g.Context(projects[1], (s.steps[:L] + altered)[:L], [], np.random.default_rng(0),
                                          None, 1), 5)
            assert [c.mask.tobytes() for c in a] == [c.mask.tobytes() for c in b], (name, L)


def test_events_skip_goal_independent_moves(tmp_path):
    projects, sessions = g.load(_write_repo(tmp_path))
    s = next(x for x in sessions if x.session_id == 1)
    ev = r.events(s.steps)
    # Session 1: group, filter, filter, sort -> the sort is skipped.
    assert [e.kind for e in ev] == ['group', 'filter', 'filter']
    assert ev[1].before == () and ev[1].grouping == 'info_line'
