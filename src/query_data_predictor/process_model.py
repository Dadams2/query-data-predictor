"""A process model of exploration fitted to logs in the `exploration_logs` vocabulary.

The model is an input-output hidden Markov model over latent strategies
(modes). Each step's mode emits

    the action, conditioned on the mode, the previous action and the previous
    step's result size (so an empty or huge result can change what the analyst
    does next), and
    the step's annotations (size, sel, gap, progress, unusual), each a
    categorical given the mode, skipped where the source does not record it.

The action table is shrunk towards P(action | mode, previous action) and that
towards P(action | mode). With one mode the model is a first-order Markov chain
over actions conditioned on result size; more modes add persistent strategies
on top of it. A session ends when its mode emits `stop`, so session length comes from the
modes' stop rates and how long the analyst stays in each mode. The first
step's action (`start`) is not modelled; its annotations are.

With `length_model='semimarkov'` the per-step `stop` is dropped: each source and strategy
has its own distribution over session length (a discretised log-normal or a negative
binomial), the session's length is drawn with its strategy, and the modes emit only the
other actions. Sessions cut off by a cap (no `stop` at the end) score the length's
survival function instead of its mass.

In the pooled fit the modes' emissions are shared by all sources, while each
source has its own initial distribution and transition matrix: the sources
are assumed to share strategies and differ in how much they use each. Each
source's sessions are weighted so that every source carries the same total
weight. A per-source fit estimates everything from one source.

Baselines scored on the same held-out sessions: the action frequencies of the
source (unigram), a first-order Markov chain over actions (with a stop
action), the same chain conditioned on the previous result size, and a Markov
chain estimated from any other set of steps in this vocabulary (for example
sessions produced by a simulator). Held-out sessions are chosen by user.

    python -m query_data_predictor.process_model --steps artifacts/<logs>/steps.parquet --output artifacts/<dir>
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from .exploration_logs import ACTIONS, CHANNELS

logger = logging.getLogger(__name__)

ACT = {a: i for i, a in enumerate(ACTIONS)}
CH = list(CHANNELS)
SIZE_IN = CHANNELS['size'] + ['unknown']  # the input: the previous step's result size
STOP = ACT['stop']


# ------------------------------------------------------------------ data

@dataclass
class Seq:
    dataset: int
    session: str
    user: str
    action: np.ndarray  # (T,) action index; -1 where not modelled (the first step)
    inp: np.ndarray  # (T,) previous size bin, index into SIZE_IN
    prev: np.ndarray  # (T,) previous action index (`start` for the second step)
    obs: dict  # channel -> (T,) index or -1
    final_atoms: int = 0  # predicates in the session's last filtered state (its destination in hindsight)


def sequences(steps: pd.DataFrame, datasets: list[str]) -> list[Seq]:
    dsi = {d: i for i, d in enumerate(datasets)}
    out = []
    steps = steps[steps.dataset.isin(datasets)].sort_values(['dataset', 'session', 'step'])
    for (ds, sid), g in steps.groupby(['dataset', 'session'], sort=False):
        act = g.action.map(ACT).to_numpy().astype(int)
        prev_act = np.r_[ACT['start'], act[:-1]]
        act[0] = -1
        size = g['size'].to_numpy()
        prev = np.r_[['unknown'], size[:-1]]
        inp = np.array([SIZE_IN.index(s) if s in SIZE_IN[:-1] else len(SIZE_IN) - 1 for s in prev])
        obs = {c: np.array([CHANNELS[c].index(v) if v in CHANNELS[c] else -1 for v in g[c].to_numpy()])
               for c in CH}
        filtered = g.n_atoms.to_numpy()[g.n_atoms.to_numpy() > 0] if 'n_atoms' in g else []
        out.append(Seq(dsi[ds], str(sid), str(g.user.iloc[0]), act, inp, prev_act, obs,
                       int(filtered[-1]) if len(filtered) else 0))
    return out


def split_users(seqs: list[Seq], test_share: float = 0.2, salt: str = 'process-model') -> tuple[list, list]:
    """Held-out sessions: those whose user hashes into the test share (per source, deterministic)."""
    def test(s):
        h = hashlib.sha256(f'{salt}:{s.dataset}:{s.user}'.encode()).digest()
        return int.from_bytes(h[:4], 'big') / 2 ** 32 < test_share
    return [s for s in seqs if not test(s)], [s for s in seqs if test(s)]


# ------------------------------------------------------------------ session length

class LengthModel:
    """Session length L >= 1 (steps before `stop`, counting the first) per source and strategy.

    lognormal: P(L = l) = F(l + 1/2) - F(l - 1/2), F the log-normal CDF (and F(1/2) taken as 0).
    negbin: L - 1 ~ NegBin(n, p). Fits are weighted maximum likelihood on expected counts,
    shrunk towards the source's length distribution with `prior` pseudo-sessions."""

    FAMILIES = ('lognormal', 'negbin')

    def __init__(self, family: str, n_datasets: int, strategies: int, prior: float = 2.0):
        assert family in self.FAMILIES, family
        self.family, self.prior = family, prior
        self.theta = np.zeros((n_datasets, strategies, 2))  # lognormal (mu, log sigma); negbin (log mean, log n)
        self._cache = {}

    def _dist(self, th):
        from scipy import stats
        if self.family == 'lognormal':
            return stats.lognorm(s=np.exp(th[1]), scale=np.exp(th[0]))
        # bounded: with n in the 1e16s scipy's pmf loses precision and the fit runs off to
        # log-likelihoods above zero
        n = np.exp(np.clip(th[1], -6.0, 8.0))
        m = np.exp(np.clip(th[0], -6.0, 8.0))
        return stats.nbinom(n, n / (n + m))

    def _logp(self, th, ls: np.ndarray, censored: np.ndarray) -> np.ndarray:
        """log P(L = l), or log P(L >= l) where censored."""
        d = self._dist(th)
        ls = np.asarray(ls, dtype=float)
        if self.family == 'lognormal':
            lo = np.where(ls <= 1, 0.0, d.cdf(ls - 0.5))
            hi = np.where(censored, 1.0, d.cdf(ls + 0.5))
            out = np.log(np.maximum(hi - lo, 1e-300))
        else:
            out = np.where(censored, d.logsf(ls - 2), d.logpmf(ls - 1))
        return np.maximum(out, -700.0)

    def logp(self, dataset: int, length: int, censored: bool) -> np.ndarray:
        """Per strategy."""
        key = (dataset, length, censored)
        if key not in self._cache:
            self._cache[key] = np.array([float(self._logp(self.theta[dataset, j], [length], [censored])[0])
                                         for j in range(self.theta.shape[1])])
        return self._cache[key]

    def _mle(self, ls, cens, w, start):
        from scipy.optimize import minimize
        f = lambda th: -float((w * self._logp(th, ls, cens)).sum()) / w.sum()
        r = minimize(f, start, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-7, maxiter=400))
        return r.x

    def init(self, data: dict, rng):
        """data: dataset -> (lengths, censored); every strategy starts at the source's fit, its
        scale jittered to break symmetry."""
        self.base = {}
        for d, (ls, cens) in data.items():
            ls, cens = np.asarray(ls, dtype=float), np.asarray(cens, dtype=bool)
            u, inv = np.unique(np.c_[ls, cens], axis=0, return_inverse=True)
            w = np.bincount(inv.ravel(), minlength=len(u)).astype(float)
            m = np.log(max(np.mean(ls), 1.0))
            start = np.array([np.log(max(np.median(ls), 1.0)), np.log(0.8)]) if self.family == 'lognormal' \
                else np.array([m, 0.0])
            th = self._mle(u[:, 0], u[:, 1].astype(bool), w, start)
            self.base[d] = (u[:, 0], u[:, 1].astype(bool), w / w.sum())
            for j in range(self.theta.shape[1]):
                self.theta[d, j] = th + np.array([rng.normal(0, 0.3), 0.0])
        self._cache = {}

    def update(self, counts: dict):
        """counts: (dataset, strategy) -> {(length, censored): expected sessions}."""
        for (d, j), c in counts.items():
            if d not in self.base:
                continue
            bl, bc, bw = self.base[d]
            keys = list(c)
            ls = np.r_[[k[0] for k in keys], bl]
            cens = np.r_[np.array([k[1] for k in keys], dtype=bool), bc]
            w = np.r_[[c[k] for k in keys], self.prior * bw]
            self.theta[d, j] = self._mle(ls, cens, w, self.theta[d, j])
        self._cache = {}

    def sample(self, dataset: int, strategy: int, rng) -> int:
        d = self._dist(self.theta[dataset, strategy])
        x = d.rvs(random_state=rng)
        return int(max(1, np.rint(x))) if self.family == 'lognormal' else int(x) + 1

    def to_json(self) -> dict:
        return dict(family=self.family, prior=self.prior, theta=self.theta.tolist())

    @classmethod
    def from_json(cls, d: dict) -> 'LengthModel':
        th = np.array(d['theta'])
        m = cls(d['family'], th.shape[0], th.shape[1], d.get('prior', 2.0))
        m.theta = th
        return m

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != '_cache'} | {'_cache': {}}


def session_length(s: 'Seq') -> tuple[int, bool]:
    """Steps before `stop`, and whether the session was cut off (no `stop` at the end)."""
    if len(s.action) > 1 and s.action[-1] == STOP:
        return len(s.action) - 1, False
    return len(s.action), True


# ------------------------------------------------------------------ model

class ProcessModel:
    """Strategies x modes. A session follows one strategy; within it the analyst moves between
    that strategy's modes, and each mode emits actions and annotations. One strategy is a plain
    HMM over modes; one mode per strategy is a mixture of Markov chains. With `tied`, mode j
    emits the same way in every strategy, so strategies differ only in how they use the modes."""

    def __init__(self, k: int, n_datasets: int, channels=CH, alpha: float = 5.0, seed: int = 0,
                 strategies: int = 1, tied: bool = False, length_model: str = 'geometric',
                 length_family: str = 'lognormal'):
        rng = np.random.default_rng(seed)
        self.rng = rng
        assert length_model in ('geometric', 'semimarkov'), length_model
        self.length_model = length_model
        self.k, self.s, self.d, self.tied = k, strategies, n_datasets, tied
        self.channels, self.alpha = list(channels), alpha
        n = k * strategies
        self.emode = np.arange(n) % k if tied else np.arange(n)  # state -> emission row
        ne = k if tied else n
        self.mask = np.kron(np.eye(strategies), np.ones((k, k)))  # no moves between strategies
        self.pi = np.tile(rng.dirichlet(np.ones(n)), (n_datasets, 1))
        A = (4.0 * np.eye(n) + rng.dirichlet(np.ones(n), size=n)) * self.mask  # random, to break symmetry
        self.A = np.tile(A / A.sum(1, keepdims=True), (n_datasets, 1, 1))
        self.act = rng.dirichlet(np.ones(len(ACTIONS)), size=(ne, len(SIZE_IN), len(ACTIONS)))
        self.emit = {c: rng.dirichlet(np.ones(len(CHANNELS[c])), size=ne) for c in self.channels}
        self.env = None  # P(size | dataset, previous size, action), for sampling (set_environment)
        self.length = None
        if length_model == 'semimarkov':
            self.length = LengthModel(length_family, n_datasets, strategies)
            self._drop_stop()
            self._length_ready = False

    def _drop_stop(self):
        """Semi-Markov: lengths are drawn per strategy, so the modes never emit `stop`."""
        self.act[..., STOP] = 0.0
        self.act /= self.act.sum(-1, keepdims=True)

    @property
    def n(self) -> int:
        return self.k * self.s

    def log_b(self, s: Seq, channels=None) -> np.ndarray:
        """Emission log-probabilities per state, (T, strategies * modes)."""
        channels = self.channels if channels is None else channels
        T = len(s.action)
        lb = np.zeros((T, len(self.act)))
        m = s.action >= 0
        if self.length is not None:
            m &= s.action != STOP  # the final `stop` is the length's, not the mode's
        lb[m] += np.log(self.act[:, s.inp[m], s.prev[m], s.action[m]].T)
        for c in channels:
            o = s.obs[c]
            mm = o >= 0
            lb[mm] += np.log(self.emit[c][:, o[mm]].T)
        return lb[:, self.emode]

    def forward_backward(self, s: Seq, channels=None, need_post: bool = True):
        lb = self.log_b(s, channels)
        T, N = lb.shape
        mx = lb.max(1, keepdims=True)
        b = np.exp(lb - mx)
        A = self.A[s.dataset]
        alpha = np.empty((T, N))
        scale = np.empty(T)
        a = self.pi[s.dataset] * b[0]
        if self.length is not None:  # P(length | strategy) enters with the first state
            lw = self.length.logp(s.dataset, *session_length(s))
            mx[0] += lw.max()
            a = a * np.repeat(np.exp(lw - lw.max()), self.k)
        scale[0] = a.sum()
        alpha[0] = a / scale[0]
        for t in range(1, T):
            a = (alpha[t - 1] @ A) * b[t]
            scale[t] = a.sum()
            alpha[t] = a / scale[t]
        ll = float(np.log(scale).sum() + mx.sum())
        if not need_post:
            return ll, None, None
        beta = np.empty((T, N))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (b[t + 1] * beta[t + 1])) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)
        xi = np.zeros((N, N))
        if T > 1:
            xi = (alpha[:-1, :, None] * A[None] * (b[1:] * beta[1:])[:, None, :] / scale[1:, None, None]).sum(0)
        return ll, gamma, xi

    def fit(self, seqs: list[Seq], iters: int = 200, tol: float = 1e-4, weights: dict | None = None) -> list[float]:
        """EM. weights: per-source weight on its sessions' expected counts (default 1)."""
        weights = weights or {}
        trace = []
        n = self.n
        if self.length is not None and not self._length_ready:
            data = {}
            for s in seqs:
                L, c = session_length(s)
                data.setdefault(s.dataset, ([], []))
                data[s.dataset][0].append(L)
                data[s.dataset][1].append(c)
            self.length.init(data, self.rng)
            self._length_ready = True
        for it in range(iters):
            n_len = {}
            pi = np.full((self.d, n), 1.0)
            A = (np.ones((self.d, n, n)) + 4.0 * np.eye(n)) * self.mask
            ne = len(self.act)
            n_act = np.zeros((ne, len(SIZE_IN), len(ACTIONS), len(ACTIONS)))
            n_emit = {c: np.zeros((ne, len(CHANNELS[c]))) for c in self.channels}
            total = 0.0
            for s in seqs:
                ll, g, xi = self.forward_backward(s)
                w = weights.get(s.dataset, 1.0)
                total += w * ll
                g = g * w
                pi[s.dataset] += g[0]
                A[s.dataset] += xi * w
                if self.length is not None:
                    key = session_length(s)
                    for j, p in enumerate(g[0].reshape(self.s, self.k).sum(1)):
                        c = n_len.setdefault((s.dataset, j), {})
                        c[key] = c.get(key, 0.0) + p
                if self.tied:
                    g = g.reshape(len(g), self.s, self.k).sum(1)  # per emission row
                m = s.action >= 0
                if self.length is not None:
                    m &= s.action != STOP
                np.add.at(n_act, (slice(None), s.inp[m], s.prev[m], s.action[m]), g[m].T)
                for c in self.channels:
                    o = s.obs[c]
                    mm = o >= 0
                    np.add.at(n_emit[c], (slice(None), o[mm]), g[mm].T)
            trace.append(total)
            self.pi = pi / pi.sum(1, keepdims=True)
            self.A = A / A.sum(2, keepdims=True)
            # P(a | mode) <- P(a | mode, previous action) <- P(a | mode, previous size, previous action)
            p1 = n_act.sum((1, 2)) + 0.5
            p1 /= p1.sum(1, keepdims=True)
            n2 = n_act.sum(1)
            p2 = (n2 + self.alpha * p1[:, None, :]) / (n2.sum(2, keepdims=True) + self.alpha)
            self.act = (n_act + self.alpha * p2[:, None]) / (n_act.sum(3, keepdims=True) + self.alpha)
            if self.length is not None:
                self._drop_stop()
                self.length.update(n_len)
            for c in self.channels:
                e = n_emit[c] + 0.5
                self.emit[c] = e / e.sum(1, keepdims=True)
            if it > 5 and abs(trace[-1] - trace[-2]) < tol * abs(trace[-2]):
                break
        return trace

    def set_environment(self, seqs: list[Seq]):
        """How results respond to actions in each source: P(size | previous size, action), smoothed.
        This stands in for the data when sampling sessions from the model alone."""
        e = np.full((self.d, len(SIZE_IN), len(ACTIONS), len(SIZE_IN)), 0.1)
        for s in seqs:
            size = s.obs['size'] if 'size' in s.obs else np.full(len(s.action), -1)
            out = np.where(size >= 0, size, len(SIZE_IN) - 1)
            m = s.action >= 0
            np.add.at(e, (s.dataset, s.inp[m], s.action[m], out[m]), 1)
        self.env = e / e.sum(3, keepdims=True)
        first = np.full((self.d, len(SIZE_IN)), 0.1)
        for s in seqs:
            size = s.obs['size'][0] if 'size' in s.obs else -1
            first[s.dataset, size if size >= 0 else len(SIZE_IN) - 1] += 1
        self.env_first = first / first.sum(1, keepdims=True)

    def loglik(self, seqs: list[Seq], channels=None) -> float:
        return sum(self.forward_backward(s, channels, need_post=False)[0] for s in seqs)

    def posterior(self, s: Seq) -> np.ndarray:
        return self.forward_backward(s)[1]

    def strategy_posterior(self, s: Seq) -> np.ndarray:
        """P(strategy | whole session)."""
        return self.posterior(s)[0].reshape(self.s, self.k).sum(1)

    def to_json(self, datasets: list[str]) -> dict:
        return dict(k=self.k, strategies=self.s, tied=self.tied, datasets=datasets, actions=ACTIONS, size_inputs=SIZE_IN,
                    channels={c: CHANNELS[c] for c in self.channels},
                    pi=self.pi.tolist(), A=self.A.tolist(), act=self.act.tolist(),
                    emit={c: v.tolist() for c, v in self.emit.items()},
                    env=None if self.env is None else self.env.tolist(),
                    env_first=None if self.env is None else self.env_first.tolist(),
                    length_model=self.length_model,
                    length=None if self.length is None else self.length.to_json())

    @classmethod
    def from_json(cls, d: dict) -> 'ProcessModel':
        """act[emission row][previous size][previous action][action]; states are strategy * k + mode,
        and a state's emission row is its mode when tied, else the state."""
        m = cls(d['k'], len(d['datasets']), list(d['channels']), strategies=d.get('strategies', 1),
                tied=d.get('tied', False), length_model=d.get('length_model', 'geometric'))
        m.pi, m.A, m.act = np.array(d['pi']), np.array(d['A']), np.array(d['act'])
        if d.get('length') is not None:
            m.length, m._length_ready = LengthModel.from_json(d['length']), True
        m.emit = {c: np.array(v) for c, v in d['emit'].items()}
        if d.get('env') is not None:
            m.env, m.env_first = np.array(d['env']), np.array(d['env_first'])
        return m

    def step(self, dataset: int, state: int, prev_size: int, prev: int, rng) -> tuple[int, int]:
        """The next state and action, given the current state, previous size bin and action."""
        state = rng.choice(self.n, p=self.A[dataset, state])
        return state, rng.choice(len(ACTIONS), p=self.act[self.emode[state], prev_size, prev])

    def draw_length(self, dataset: int, state: int, rng) -> int | None:
        """Semi-Markov: the session's length (steps before `stop`) for the strategy of its first
        state; None for the geometric model, where `stop` comes from `step`."""
        if self.length is None:
            return None
        return self.length.sample(dataset, int(state // self.k), rng)

    def sample(self, dataset: int, rng, max_steps: int = 400) -> pd.DataFrame:
        """One session from the model and the source's environment: per step the strategy, mode,
        action, result size and annotations (the first step is `start`)."""
        rows = []
        z = rng.choice(self.n, p=self.pi[dataset])
        prev = ACT['start']
        size = rng.choice(len(SIZE_IN), p=self.env_first[dataset])
        L = self.draw_length(dataset, z, rng)
        for t in range(max_steps):
            if L is not None and t == L:
                rows.append(dict(step=t, strategy=int(z // self.k), mode=int(z % self.k), action='stop'))
                break
            if t > 0:
                prev_size = size
                z, a = self.step(dataset, z, prev_size, prev, rng)
                prev = a
                size = rng.choice(len(SIZE_IN), p=self.env[dataset, prev_size, a])
                a = ACTIONS[a]
            else:
                a = 'start'
            row = dict(step=t, strategy=int(z // self.k), mode=int(z % self.k), action=a)
            if a == 'stop':
                rows.append(row)
                break
            row['size'] = SIZE_IN[size] if size < len(SIZE_IN) - 1 else ''
            for c in self.channels:
                if c != 'size':
                    row[c] = CHANNELS[c][rng.choice(len(CHANNELS[c]), p=self.emit[c][self.emode[z]])]
            rows.append(row)
        return pd.DataFrame(rows)


# ------------------------------------------------------------------ baselines

class Markov:
    """First-order chain over actions (the first step's action is not scored), optionally
    conditioned on the previous result size, add-`alpha` smoothed."""

    def __init__(self, seqs: list[Seq], conditioned: bool = False, alpha: float = 0.5, order: int = 1):
        self.conditioned = conditioned
        n_in = len(SIZE_IN) if conditioned else 1
        self.order = order
        n_prev = len(ACTIONS) + 1  # previous action, or none
        counts = np.full((n_in, n_prev, len(ACTIONS)), alpha)
        if order == 0:
            counts = np.full((n_in, 1, len(ACTIONS)), alpha)
        for s in seqs:
            for t in range(1, len(s.action)):
                i, p = self._key(s, t)
                counts[i, p, s.action[t]] += 1
        counts[:, :, ACT['start']] = 0  # never generated after the first step
        self.p = counts / counts.sum(2, keepdims=True)

    def _key(self, s: Seq, t: int):
        i = s.inp[t] if self.conditioned else 0
        if self.order == 0:
            return i, 0
        prev = s.action[t - 1]
        return i, (prev if prev >= 0 else len(ACTIONS))

    def loglik(self, seqs: list[Seq]) -> float:
        return float(sum(np.log(self.p[self._key(s, t) + (s.action[t],)]) for s in seqs
                         for t in range(1, len(s.action))))

    def sample(self, rng, max_steps: int = 400) -> list[str]:
        out, prev = ['start'], len(ACTIONS)
        for _ in range(max_steps):
            a = rng.choice(len(ACTIONS), p=self.p[0, prev if self.order else 0])
            out.append(ACTIONS[a])
            if a == STOP:
                break
            prev = a
        return out


def n_scored(seqs: list[Seq]) -> int:
    return sum(len(s.action) - 1 for s in seqs)


# ------------------------------------------------------------------ checks

def session_stats(df: pd.DataFrame) -> dict:
    """Statistics of a set of sessions (columns session, step, action and annotations)."""
    acts = df[~df.action.isin(['start', 'stop'])]
    lengths = df[df.action != 'stop'].groupby('session').size()
    out = dict(sessions=int(lengths.size), len_median=float(lengths.median()), len_mean=float(lengths.mean()),
               len_p90=float(lengths.quantile(0.9)))
    mix = acts.action.value_counts(normalize=True)
    out['mix'] = {a: float(mix.get(a, 0.0)) for a in ACTIONS if a not in ('start', 'stop')}
    out['revisit'] = float(acts.action.isin(['backtrack', 'switch']).mean()) if len(acts) else 0.0
    a = df.sort_values(['session', 'step'])
    same = (a.action == a.groupby('session').action.shift()) & ~a.action.isin(['start', 'stop'])
    out['repeat'] = float(same[~a.action.isin(['start', 'stop'])].mean()) if len(acts) else 0.0
    for c in CH:
        if c in df:
            v = df[c][df[c].isin(CHANNELS[c])]
            if len(v):
                vc = v.value_counts(normalize=True)
                out[c] = {x: float(vc.get(x, 0.0)) for x in CHANNELS[c]}
    out['lengths'] = lengths.to_numpy()
    return out


def tv(p: dict, q: dict) -> float:
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in keys)


def ks(x: np.ndarray, y: np.ndarray) -> float:
    grid = np.union1d(x, y)
    fx = np.searchsorted(np.sort(x), grid, side='right') / len(x)
    fy = np.searchsorted(np.sort(y), grid, side='right') / len(y)
    return float(np.abs(fx - fy).max())


def compare(real: dict, sim: dict) -> dict:
    out = dict(len_ks=ks(real['lengths'], sim['lengths']), mix_tv=tv(real['mix'], sim['mix']),
               revisit=(real['revisit'], sim['revisit']), repeat=(real['repeat'], sim['repeat']),
               len_median=(real['len_median'], sim['len_median']), len_p90=(real['len_p90'], sim['len_p90']))
    for c in CH:
        if c in real and c in sim:
            out[f'{c}_tv'] = tv(real[c], sim[c])
    return out


def describe_modes(model: ProcessModel, datasets: list[str], seqs: list[Seq]) -> pd.DataFrame:
    """Per state (strategy, mode): expected action mix, annotation profile, expected dwell and
    occupancy per source."""
    n = model.n
    occ = np.zeros((len(datasets), n))
    marg = np.zeros((n, len(ACTIONS)))  # expected action counts per state, over all sources
    for s in seqs:
        g = model.posterior(s)
        occ[s.dataset] += g.sum(0)
        m = s.action >= 0
        np.add.at(marg.T, s.action[m], g[m])
    occ /= occ.sum(1, keepdims=True)
    marg /= np.maximum(marg.sum(1, keepdims=True), 1e-12)
    rows = []
    for z in range(n):
        row = dict(state=z, strategy=z // model.k, mode=z % model.k)
        top = np.argsort(-marg[z])[:4]
        row['actions'] = ', '.join(f'{ACTIONS[i]} {marg[z, i]:.2f}' for i in top)
        for c in model.channels:
            e = model.emit[c][model.emode[z]]
            row[c] = ', '.join(f'{CHANNELS[c][i]} {e[i]:.2f}' for i in np.argsort(-e)[:2])
        row['dwell'] = float(np.mean([1 / max(1 - model.A[d, z, z], 1e-9) for d in range(model.d)]))
        for d, name in enumerate(datasets):
            row[f'occ_{name}'] = round(float(occ[d, z]), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def approach(s: Seq) -> float:
    """(closer - farther) / (closer + farther) over a session's steps: how directly it approached
    where it ended. The last step that changed the distance is left out, since it always reaches
    the endpoint; NaN when no other step changed it (or without progress annotations)."""
    p = s.obs['progress']
    moved = np.flatnonzero((p == 0) | (p == 2))
    p = p[moved[:-1]]
    c, f = (p == 0).sum(), (p == 2).sum()
    return (c - f) / (c + f) if c + f else np.nan


def describe_strategies(model: ProcessModel, datasets: list[str], seqs: list[Seq]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per session: P(strategy) and its approach index; per strategy: share of each source's
    sessions, mode occupancy, length and approach."""
    rows = []
    for s in seqs:
        g = model.posterior(s)
        post = g[0].reshape(model.s, model.k).sum(1)
        modes = g.reshape(len(g), model.s, model.k).sum(1).mean(0)
        rows.append(dict(dataset=datasets[s.dataset], session=s.session, user=s.user, steps=len(s.action),
                         approach=approach(s), final_atoms=s.final_atoms, strategy=int(post.argmax()),
                         **{f'p{j}': float(post[j]) for j in range(model.s)},
                         **{f'mode{j}': float(modes[j]) for j in range(model.k)}))
    per = pd.DataFrame(rows)
    out = []
    for j in range(model.s):
        w = per[f'p{j}']
        row = dict(strategy=j, sessions=float(w.sum()),
                   steps_mean=float((w * per.steps).sum() / w.sum()),
                   approach_mean=float(np.nansum(w * per.approach) / w[per.approach.notna()].sum()))
        for name in datasets:
            m = per.dataset == name
            row[f'share_{name}'] = float(w[m].sum() / m.sum())
        for z in range(model.k):
            row[f'mode{z}'] = float((w * per[f'mode{z}']).sum() / w.sum())
        out.append(row)
    return per, pd.DataFrame(out)


def label_checks(model: ProcessModel, datasets: list[str], seqs: list[Seq], steps: pd.DataFrame) -> dict:
    """Do the latent states line up with labels the logs carry but the model never saw?

    APD: each step's manually coded strategy (top-down or bottom-up). Reported as the share of
    top-down steps among steps whose most likely state is each state, and Cramer's V between the
    two. ESW: steps where the student moved to the next task step, against the rate at which
    the most likely state changes there and elsewhere."""
    out = {}
    lab = steps.set_index(['dataset', 'session', 'step']).task
    for name in ('apd', 'esw'):
        if name not in datasets:
            continue
        d = datasets.index(name)
        rows = []
        for s in seqs:
            if s.dataset != d:
                continue
            path = model.posterior(s).argmax(1)
            tasks = [lab.get((name, s.session, t), '') for t in range(len(path))]
            for t in range(len(path)):
                rows.append(dict(state=int(path[t]), task=tasks[t], switch=t > 0 and path[t] != path[t - 1],
                                 boundary=t > 0 and tasks[t] != tasks[t - 1]))
        r = pd.DataFrame(rows)
        if name == 'apd':
            r = r[r.task.isin(['top-down', 'bottom-up'])]
            tab = pd.crosstab(r.state, r.task)
            if tab.shape[0] > 1 and tab.shape[1] > 1:
                from scipy.stats import chi2_contingency
                chi2 = chi2_contingency(tab)[0]
                v = float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1))))
            else:
                v = 0.0
            out['apd'] = dict(steps=int(len(r)), cramers_v=v,
                              top_down_share_by_state=(tab['top-down'] / tab.sum(1)).round(3).to_dict()
                              if 'top-down' in tab else {},
                              steps_by_state=tab.sum(1).to_dict())
        else:
            b = r[r.boundary]
            nb = r[~r.boundary & (r.index > 0)]
            out['esw'] = dict(boundaries=int(len(b)), switch_at_boundary=float(b.switch.mean()),
                              switch_elsewhere=float(nb.switch.mean()))
    return out


def _fit_one(job):
    k, strategies, n_datasets, seed, seqs, channels, length = job
    m = ProcessModel(k, n_datasets, channels=channels, seed=seed, strategies=strategies,
                     length_model='geometric' if length == 'geometric' else 'semimarkov',
                     length_family=length if length != 'geometric' else 'lognormal')
    n = np.bincount([s.dataset for s in seqs], weights=[len(s.action) for s in seqs], minlength=n_datasets)
    trace = m.fit(seqs, weights={d: n.sum() / (len(n) * n[d]) for d in range(n_datasets) if n[d] > 0})
    return m, trace[-1]


def fit_best(jobs, workers: int) -> dict:
    """Fit every (key, k, strategies, n_datasets, seed, seqs, channels, length) job; keep the best training
    fit per key."""
    from concurrent.futures import ProcessPoolExecutor
    best = {}
    with ProcessPoolExecutor(workers) as ex:
        for key, (m, ll) in zip([j[0] for j in jobs], ex.map(_fit_one, [j[1:] for j in jobs])):
            if key not in best or ll > best[key][1]:
                best[key] = (m, ll)
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--k', type=int, nargs='+', default=[1, 2, 4, 6], help='modes')
    ap.add_argument('--strategies', type=int, nargs='+', default=[1, 2, 3, 4])
    ap.add_argument('--restarts', type=int, default=3)
    ap.add_argument('--baseline-steps', type=Path, nargs='*', default=[],
                    help='steps from other generators (e.g. simulators), scored as Markov baselines')
    ap.add_argument('--sims', type=int, default=2000, help='sessions sampled per source for the checks')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--channels', nargs='*', default=['progress', 'gap'], choices=CH,
                    help='annotations the modes emit (size is an input either way)')
    ap.add_argument('--length-model', default='geometric', choices=['geometric', 'lognormal', 'negbin'],
                    help='session length: geometric (per-step stop) or a semi-Markov length per strategy')
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.output.exists():
        print(f'{args.output} exists; refusing to overwrite', file=sys.stderr)
        return 1
    steps = pd.read_parquet(args.steps)
    if 'fit_excluded' in steps:  # sources the step builder flags as unfit for the model (IPUMS)
        logger.info('excluded from the fit: %s', sorted(steps[steps.fit_excluded].dataset.unique()))
        steps = steps[~steps.fit_excluded]
    datasets = sorted(steps.dataset.unique())
    seqs = sequences(steps, datasets)
    train, test = split_users(seqs)
    logger.info('%d sessions (%d train, %d test) from %s', len(seqs), len(train), len(test), datasets)
    args.output.mkdir(parents=True)

    def by_ds(xs, d):
        return [s for s in xs if s.dataset == d]

    def local(xs):
        return [Seq(0, s.session, s.user, s.action, s.inp, s.prev, s.obs, s.final_atoms) for s in xs]

    def scored(model, label, name, te):
        n = max(n_scored(te), 1)
        return dict(model=label, dataset=name, test_steps=n_scored(te),
                    ll_action=model.loglik(te, channels=[]) / n, ll_all=model.loglik(te) / n)

    grid = [(st, k) for st in args.strategies for k in args.k]
    # ---- pooled fits over the grid; the choice is by held-out likelihood over all sources
    best = fit_best([((st, k), k, st, len(datasets), r, train, args.channels, args.length_model)
                     for st, k in grid for r in range(args.restarts)], args.workers)
    rows = []
    for st, k in grid:
        for d, name in enumerate(datasets):
            rows.append(scored(best[(st, k)][0], f'pooled S={st} K={k}', name, by_ds(test, d)))
    sel = pd.DataFrame(rows)
    totals = sel.groupby('model').apply(lambda g: (g.ll_all * g.test_steps).sum())
    st_best, k_best = next((st, k) for st, k in grid if f'pooled S={st} K={k}' == totals.idxmax())
    pooled = best[(st_best, k_best)][0]
    pooled.set_environment(seqs)
    # ---- per-source fits over the same grid, each choosing its own size
    best = fit_best([((name, st, k), k, st, 1, r, local(by_ds(train, d)), args.channels, args.length_model)
                     for d, name in enumerate(datasets) for st, k in grid for r in range(args.restarts)],
                    args.workers)
    per, per_choice = {}, {}
    for d, name in enumerate(datasets):
        te = local(by_ds(test, d))
        cand = {(st, k): scored(best[(name, st, k)][0], f'per-source S={st} K={k}', name, te) for st, k in grid}
        rows += list(cand.values())
        per_choice[name] = max(cand, key=lambda x: cand[x]['ll_all'])
        per[name] = best[(name,) + per_choice[name]][0]
        per[name].set_environment(local(by_ds(seqs, d)))
        tr = by_ds(train, d)
        for label, base in [('unigram', Markov(tr, order=0)), ('markov', Markov(tr)),
                            ('markov+size', Markov(tr, conditioned=True))]:
            rows.append(dict(model=label, dataset=name, test_steps=n_scored(te),
                             ll_action=base.loglik(te) / max(n_scored(te), 1)))
    sims = {}
    for path in args.baseline_steps:
        b = pd.read_parquet(path)
        for gen, g in b.groupby('dataset'):
            bm = Markov(sequences(g, [gen]))
            sims[gen] = (bm, g)
            for d, name in enumerate(datasets):
                te = by_ds(test, d)
                rows.append(dict(model=f'sim:{gen}', dataset=name, test_steps=n_scored(te),
                                 ll_action=bm.loglik(local(te)) / max(n_scored(te), 1)))
    table = pd.DataFrame(rows)
    table.to_csv(args.output / 'heldout_ll.csv', index=False)

    # ---- posterior predictive checks on each source
    rng = np.random.default_rng(0)
    checks = []
    for d, name in enumerate(datasets):
        real = session_stats(steps[steps.dataset == name])
        trunc = 200 if name == 'sdss' else 400
        for label, gen in [('pooled', lambda: pooled.sample(d, rng, trunc)),
                           ('per-source', lambda: per[name].sample(0, rng, trunc))]:
            sim = pd.concat([gen().assign(session=i) for i in range(args.sims)])
            checks.append(dict(dataset=name, model=label, **compare(real, session_stats(sim))))
        mk = Markov(by_ds(train, d))
        sim = pd.concat([pd.DataFrame(dict(action=mk.sample(rng, trunc))).assign(
            session=i, step=lambda x: np.arange(len(x))) for i in range(args.sims)])
        checks.append(dict(dataset=name, model='markov', **compare(real, session_stats(sim))))
        for gen, (_, g) in sims.items():
            checks.append(dict(dataset=name, model=f'sim:{gen}', **compare(real, session_stats(g))))
    pd.DataFrame(checks).to_csv(args.output / 'checks.csv', index=False)

    checks_labels = label_checks(pooled, datasets, seqs, steps)
    (args.output / 'label_checks.json').write_text(json.dumps(checks_labels, indent=1))
    modes = describe_modes(pooled, datasets, seqs)
    modes.to_csv(args.output / 'modes.csv', index=False)
    sessions, strategies = describe_strategies(pooled, datasets, seqs)
    sessions.to_csv(args.output / 'sessions.csv', index=False)
    strategies.to_csv(args.output / 'strategies.csv', index=False)
    if sims:  # approach index of the simulators' sessions, for comparison
        b = pd.concat(g for _, g in sims.values())
        bs = sequences(b, sorted(b.dataset.unique()))
        names = sorted(b.dataset.unique())
        pd.DataFrame([dict(dataset=names[s.dataset], session=s.session, steps=len(s.action), approach=approach(s),
                           final_atoms=s.final_atoms)
                      for s in bs]).to_csv(args.output / 'sim_sessions.csv', index=False)
    (args.output / 'model.json').write_text(json.dumps(pooled.to_json(datasets)))
    for name, m in per.items():
        (args.output / f'model-{name}.json').write_text(json.dumps(m.to_json([name])))
    json.dump(dict(length_model=args.length_model, pooled=dict(strategies=st_best, k=k_best), per_source={n: dict(strategies=c[0], k=c[1])
              for n, c in per_choice.items()}, channels=args.channels, datasets=datasets,
                   train=len(train), test=len(test),
                   real={n: {k: v for k, v in session_stats(steps[steps.dataset == n]).items() if k != 'lengths'}
                         for n in datasets}),
              open(args.output / 'summary.json', 'w'), indent=1)
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(table.pivot_table(index='model', columns='dataset', values='ll_action').round(3).to_string())
        print(pd.DataFrame(checks).round(3).to_string())
        print(modes.to_string())
        print(strategies.round(3).to_string())
        print(json.dumps(checks_labels, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
