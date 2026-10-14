"""Goal recognition over candidate destinations, independent of the dataset.

A state is a description with at most one predicate per attribute (a dict
field -> atom); `grouping` is the attribute the display is grouped by, if any.
An observed action is an Event: the state and grouping it was applied to, its
kind ('filter', 'relax' or 'group'), and the state and grouping it produced.

The analyst model (after Ramirez & Geffner 2010 and Baker et al. 2009) is
Boltzmann over the change in distance to the goal: P(a | s, G) is proportional
to exp(-beta * delta_d(a)). Distance counts goal predicates the state is missing
(half when the display is grouped by that attribute) plus predicates the goal
does not have. The alternatives at each step are: put any vocabulary atom on its
attribute (adding or replacing), drop a predicate, or group by an attribute.
The normaliser has a closed form per attribute, so hundreds of goals are cheap.
`brute_force_log_z` enumerates the same alternatives for testing.

Callers turn their own logs into Events, skipping moves whose likelihood does
not depend on the goal (going back, mistyped filters, sorting, projecting).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Hashable, Iterable

import numpy as np
from scipy.optimize import minimize_scalar


@dataclass(frozen=True)
class Event:
    before: tuple  # tuple of atoms, at most one per field
    grouping: str | None
    kind: str  # 'filter' | 'relax' | 'group'
    after: tuple
    after_grouping: str | None


@dataclass
class Space:
    """The analyst's alternatives: number of vocabulary atoms per attribute, and the vocabulary itself."""
    nf: dict[str, int]
    vocab: set

    @classmethod
    def from_atoms(cls, atoms: Iterable) -> 'Space':
        nf: dict[str, int] = {}
        vocab = set()
        for a in atoms:
            nf[a.field] = nf.get(a.field, 0) + 1
            vocab.add(a)
        return cls(nf, vocab)


def as_state(atoms) -> dict:
    s = {}
    for a in atoms:
        s[a.field] = a
    return s


def distance(state: dict, grouping, goal: dict) -> float:
    d = 0.0
    for f, t in goal.items():
        if state.get(f) != t:
            d += 0.5 if grouping == f and f not in state else 1.0
    return d + sum(1 for f, a in state.items() if goal.get(f) != a)


def delta_table(state: dict, grouping, goal: dict, space: Space) -> list[tuple[float, int]]:
    """(change in distance, number of alternatives with that change) over the action space."""
    H = 0.5 if (grouping is not None and grouping in goal and grouping not in state) else 0.0
    out = []
    for f, n in space.nf.items():
        in_goal = f in goal
        if f in state:
            x = state[f]
            if in_goal:
                if x == goal[f]:
                    out.append((2.0 + H, n - 1 if x in space.vocab else n))  # change away from the goal value
                    out.append((1.0 + H, 1))  # drop a correct predicate
                else:
                    reach = 1 if goal[f] in space.vocab else 0
                    others = n - reach - (1 if x in space.vocab else 0)
                    out.append((-2.0 + H, reach))
                    out.append((0.0 + H, others))
                    out.append((-1.0 + H, 1))
            else:
                out.append((0.0 + H, n - (1 if x in space.vocab else 0)))
                out.append((-1.0 + H, 1))
        else:
            if in_goal and goal[f] in space.vocab:
                out.append((-1.0 + H, 1))
                out.append((1.0 + H, n - 1))
            else:
                out.append((1.0 + H, n))
            if grouping != f:
                out.append((H - (0.5 if in_goal else 0.0), 1))
    for f, x in state.items():  # predicates on attributes outside the vocabulary can still be dropped
        if f not in space.nf:
            out.append(((1.0 if goal.get(f) == x else -1.0) + H, 1))
    return [(d, c) for d, c in out if c > 0]


def event_delta(event: Event, goal: dict) -> float:
    before = as_state(event.before)
    d0 = distance(before, event.grouping, goal)
    if event.kind == 'group':
        return distance(before, event.after_grouping, goal) - d0
    return distance(as_state(event.after), None, goal) - d0


def event_log_prob(event: Event, goal: dict, space: Space, beta: float) -> float:
    table = delta_table(as_state(event.before), event.grouping, goal, space)
    deltas = np.array([d for d, _ in table])
    counts = np.array([c for _, c in table], dtype=float)
    delta = event_delta(event, goal)
    if math.isinf(beta):
        dmin = deltas.min()
        return -math.log(counts[deltas == dmin].sum()) if delta <= dmin + 1e-9 else -math.inf
    logits = -beta * deltas
    m = logits.max()
    log_z = m + math.log(float((counts * np.exp(logits - m)).sum()))
    return -beta * delta - log_z


def brute_force_log_z(event: Event, goal: dict, space_atoms: list, beta: float) -> float:
    """Enumerate the alternatives explicitly (tests only)."""
    state = as_state(event.before)
    d0 = distance(state, event.grouping, goal)
    deltas = []
    for a in space_atoms:
        if state.get(a.field) == a:
            continue
        s = dict(state)
        s[a.field] = a
        deltas.append(distance(s, None, goal) - d0)
    for f in list(state):
        s = dict(state)
        s.pop(f)
        deltas.append(distance(s, None, goal) - d0)
    for f in {a.field for a in space_atoms}:
        if f not in state and f != event.grouping:
            deltas.append(distance(state, f, goal) - d0)
    logits = -beta * np.array(deltas)
    m = logits.max()
    return m + math.log(float(np.exp(logits - m).sum()))


def log_likelihood(events: list[Event], goal_atoms, space: Space, beta: float) -> float:
    goal = as_state(goal_atoms)
    return float(sum(max(event_log_prob(e, goal, space, beta), -1e6) for e in events))


class Recogniser:
    """Posterior over candidate goals, extended incrementally as a session's events arrive."""

    def __init__(self, space: Space, beta: float):
        self.space, self.beta = space, beta
        self._cache: dict[Hashable, tuple[int, float]] = {}

    def posterior(self, goals: list[tuple], events: list[Event]) -> np.ndarray:
        ll = np.empty(len(goals))
        for i, g in enumerate(goals):
            n, total = self._cache.get(g, (0, 0.0))
            if n > len(events):
                n, total = 0, 0.0
            goal = as_state(g)
            for e in events[n:]:
                total += max(event_log_prob(e, goal, self.space, self.beta), -1e6)
            self._cache[g] = (len(events), total)
            ll[i] = total
        post = np.exp(ll - ll.max())
        return post / post.sum()


def fit_beta(pairs: list[tuple[list[Event], tuple]], space_of: Callable[[int], Space] | Space,
             bounds=(0.0, 30.0)) -> float:
    """Maximum-likelihood beta for sessions' events toward their (hindsight) goals.

    pairs: [(events, goal_atoms, space_key)] or [(events, goal_atoms)] with a single Space.
    """
    def nll(beta):
        total = 0.0
        for item in pairs:
            events, goal = item[0], item[1]
            space = space_of if isinstance(space_of, Space) else space_of(item[2])
            g = as_state(goal)
            for e in events:
                total -= max(event_log_prob(e, g, space, beta), -1e6)
        return total
    return float(minimize_scalar(nll, bounds=bounds, method='bounded').x)
