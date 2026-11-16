import numpy as np
import pandas as pd

from query_data_predictor.directedness import Null, excess_share, fit_beta, moves


def _walks(rng, n_sessions, q, beta=0.0, dataset='x'):
    """Sessions of 1-30 moves, each closer with the Boltzmann-tilted probability."""
    n = rng.integers(1, 31, n_sessions)
    p = q * np.exp(beta) / (q * np.exp(beta) + (1 - q) * np.exp(-beta))
    c = rng.binomial(n, p)
    return pd.DataFrame(dict(dataset=dataset, session=[str(i) for i in range(n_sessions)], n=n, c=c))


def test_error_rate_and_power():
    rng = np.random.default_rng(0)
    null = Null(_walks(rng, 20000, 0.6))
    thr = null.thresholds(1.0, 0.05)
    fresh = _walks(rng, 20000, 0.6)
    assert null.directed(fresh.n, fresh.c, 1.0, thr).mean() <= 0.055
    strong = _walks(rng, 2000, 0.6, beta=1.5)
    assert null.directed(strong.n, strong.c, 1.0, thr).mean() > 0.5
    # the beta -> 0 limit (score test) labels sessions of one length exactly as any beta > 0 does
    same = fresh[fresh.n == 6]
    assert (null.directed(same.n, same.c, 0.0, null.thresholds(0.0, 0.05))
            == null.directed(same.n, same.c, 2.0, null.thresholds(2.0, 0.05))).all()


def test_fit_beta_recovers_a_mixture():
    rng = np.random.default_rng(1)
    null = Null(_walks(rng, 20000, 0.6))
    mix = pd.concat([_walks(rng, 3000, 0.6, beta=1.0), _walks(rng, 3000, 0.6)], ignore_index=True)
    beta, pi, _ = fit_beta(mix, null)
    assert 0.8 < beta < 1.2 and 0.4 < pi < 0.6
    beta0, pi0, _ = fit_beta(_walks(rng, 5000, 0.6), null)
    assert beta0 < 0.15 or pi0 < 0.05  # on random walks there is no Boltzmann component to speak of


def test_excess_share_is_a_lower_bound():
    rng = np.random.default_rng(2)
    null = Null(_walks(rng, 20000, 0.6))
    assert excess_share(_walks(rng, 5000, 0.6), null) < 0.03
    mix = pd.concat([_walks(rng, 2000, 0.6, beta=5.0), _walks(rng, 2000, 0.6)], ignore_index=True)
    assert 0.4 < excess_share(mix, null) <= 0.55


def test_moves_drop_the_arriving_move():
    steps = pd.DataFrame(dict(
        dataset='x', session='s', step=range(5), action=['start', 'add', 'drop', 'add', 'stop'],
        progress=['', 'closer', 'farther', 'closer', ''], distance=[2, 1, 2, 0, 0], n_atoms=[0, 1, 0, 2, 0]))
    m = moves(steps).iloc[0]
    assert (m.n, m.c, m.final_atoms) == (2, 1, 2)
