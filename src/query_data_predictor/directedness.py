"""Which sessions approach where they end: a likelihood-ratio test against random walks.

A session's moves are its steps that change the distance to its last filtered
state (`exploration_logs.distance`, the `progress` annotation), without the
last such step, which always reaches that state. A move is closer or farther.
A random walk with n moves makes each one closer with probability q0(n), the
share of closer moves among the benchmark's random walks of that length,
measured the same way (toward their own last filtered state,
`tpcds_destinations.directed_calib`). A Boltzmann walk toward the endpoint
with inverse temperature beta weights a closer move by exp(beta) and a farther
one by exp(-beta) against those odds, so each move is closer with probability

    p(beta) = q0 e^beta / (q0 e^beta + (1 - q0) e^-beta),

and a session with c closer and f farther moves has

    Lambda = log P(moves | Boltzmann, beta) - log P(moves | random)
           = c log(p / q0) + f log((1 - p) / (1 - q0)).

Only the direction of each move is used, because the size of a change in
distance depends on how each source's states are built (a SkyServer window
move is not a TPC-DS predicate). A session is directed when Lambda exceeds the
(1 - alpha) quantile of Lambda over random walks with the same number of moves
(pooled over a few lengths beyond 8 moves). For a fixed number of moves Lambda
increases with c, so within one length the label does not depend on beta;
beta matters only through the pooled lengths. When the fitted beta is 0 the
label uses the limit of Lambda / (2 beta) as beta -> 0, the excess of closer
moves c - n q0 (the locally most powerful test).

beta is fitted as a two-component mixture over sessions (Boltzmann with
weight pi, random walk otherwise) by maximum likelihood on a grid, on
sessions with at least `min_moves` moves: with one or two moves a session says
almost nothing about beta, and the many one-move sessions that move closer
push the fit to the edge of the grid. For a source's labels beta is fitted on
the other sources (each source carrying equal weight), so a source's own
sessions do not set its beta.

The current rule (approach index, `process_model.approach`) is reproduced for
comparison: a session is directed when its index exceeds the 90th percentile
of the random walks' in its length bucket.

    python -m query_data_predictor.directedness --steps artifacts/<logs>/steps.parquet \\
        --null <calib>/steps.parquet --fit artifacts/<process-model fit> --output artifacts/<dir>
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

BUCKETS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 13, 19, 28]  # lower edges of the move-count buckets
BETAS = np.round(np.arange(0.0, 5.0001, 0.01), 2)
OLD_EDGES = [0, 4, 8, 16, 32, 10 ** 9]  # the approach-index rule's step buckets (process_sim.directed_shares)


def moves(steps: pd.DataFrame) -> pd.DataFrame:
    """Per session: n moves, c of them closer, and the destination depth (predicates in the last
    filtered state)."""
    st = steps[steps.action != 'stop'].sort_values(['dataset', 'session', 'step'])
    rows = []
    for (ds, sid), g in st.groupby(['dataset', 'session'], sort=False):
        p = g.progress.to_numpy()
        p = p[(p == 'closer') | (p == 'farther')][:-1]
        filtered = g.n_atoms.to_numpy()
        filtered = filtered[filtered > 0]
        rows.append(dict(dataset=ds, session=str(sid), steps=len(g), n=len(p), c=int((p == 'closer').sum()),
                         final_atoms=int(filtered[-1]) if len(filtered) else 0))
    return pd.DataFrame(rows)


def bucket(n) -> np.ndarray:
    """Index of the move-count bucket (-1 for no moves)."""
    return np.searchsorted(BUCKETS, np.asarray(n), side='right') - 1


class Null:
    """The random walks: q0 per length bucket, and Lambda's null quantiles."""

    def __init__(self, walks: pd.DataFrame):
        self.walks = walks[walks.n > 0]
        b = bucket(self.walks.n)
        self.q0 = np.array([self.walks.c[b == i].sum() / self.walks.n[b == i].sum() for i in range(len(BUCKETS))])

    def llr(self, n, c, beta: float) -> np.ndarray:
        n, c = np.asarray(n), np.asarray(c, float)
        q = self.q0[np.clip(bucket(n), 0, None)]
        if beta == 0:  # the limit of Lambda / (2 beta) as beta -> 0: the score test, c - n q0
            return c - n * q
        p = q * np.exp(beta) / (q * np.exp(beta) + (1 - q) * np.exp(-beta))
        return c * np.log(p / q) + (n - c) * np.log((1 - p) / (1 - q))

    def thresholds(self, beta: float, alpha: float) -> np.ndarray:
        lam = self.llr(self.walks.n, self.walks.c, beta)
        b = bucket(self.walks.n)
        return np.array([np.quantile(lam[b == i], 1 - alpha) for i in range(len(BUCKETS))])

    def directed(self, n, c, beta: float, thr: np.ndarray) -> np.ndarray:
        n = np.asarray(n)
        return (n > 0) & (self.llr(n, c, beta) > thr[np.clip(bucket(n), 0, None)] + 1e-9)


def fit_beta(sess: pd.DataFrame, null: Null, weights=None, min_moves: int = 3) -> tuple[float, float, float]:
    """(beta, pi, log-likelihood): two-component mixture, Boltzmann(beta) with weight pi and the
    random walk, on sessions with at least min_moves moves; EM on pi for every beta on a grid."""
    keep = (sess.n >= min_moves).to_numpy()
    s = sess[keep]
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)[keep]
    if not len(s) or w.sum() == 0:
        return (float('nan'), float('nan'), float('nan'))
    best = (0.0, 0.0, -np.inf)
    for beta in BETAS:
        lr = np.exp(np.clip(null.llr(s.n, s.c, beta), -700, 700)) if beta > 0 else np.ones(len(s))
        pi = 0.5
        for _ in range(500):
            r = pi * lr / (pi * lr + 1 - pi)
            new = float((w * r).sum() / w.sum())
            if abs(new - pi) < 1e-8:
                break
            pi = new
        ll = float((w * np.log(pi * lr + 1 - pi)).sum())
        if ll > best[2]:
            best = (float(beta), pi, ll)
    return best


def excess_share(sess: pd.DataFrame, null: Null) -> float:
    """A lower bound on the share of sessions (with at least one move) that are not random walks.
    If a length bucket's sessions are a mixture pi * D + (1 - pi) * random walk, then for any set A
    P(A) <= pi + (1 - pi) P0(A), so pi >= (P(A) - P0(A)) / (1 - P0(A)). A is fixed in advance as
    "every move was closer" (choosing A from the data would bias the bound up). Buckets are weighted
    by their sessions and floored at 0. No per-session label is needed, so short sessions count even
    though no single one of them can be called directed at alpha."""
    s = sess[sess.n > 0]
    if not len(s):
        return float('nan')
    w = null.walks
    b_s, b_w = bucket(s.n), bucket(w.n)
    all_s, all_w = (s.c == s.n).to_numpy(), (w.c == w.n).to_numpy()
    total = 0.0
    for i in np.unique(b_s):
        p, p0 = all_s[b_s == i].mean(), all_w[b_w == i].mean()
        total += max(0.0, (p - p0) / (1 - p0)) * (b_s == i).sum()
    return total / len(s)


def equal_weights(sess: pd.DataFrame, min_moves: int = 3) -> np.ndarray:
    """Every source carries the same total weight over its sessions with at least min_moves moves."""
    eligible = sess.n >= min_moves
    per = sess[eligible].groupby('dataset').size()
    return np.where(eligible, 1.0 / sess.dataset.map(per).fillna(1).to_numpy(), 0.0)


def old_rule(sessions: pd.DataFrame, null_sessions: pd.DataFrame, quantile: float = 0.9) -> pd.Series:
    """The approach-index rule (process_sim.directed_shares), on process_model's sessions.csv."""
    null = null_sessions[null_sessions.dataset == 'sim_null'].dropna(subset=['approach'])
    thr = null.groupby(pd.cut(null.steps, OLD_EDGES, labels=False)).approach.quantile(quantile)
    b = pd.cut(sessions.steps, OLD_EDGES, labels=False)
    out = sessions.approach > b.map(thr).fillna(thr.max())
    return out.where(sessions.approach.notna())


def strategy_shares(s: pd.DataFrame, flag: str, n_strategies: int, profile: str, min_weight: float = 10.0) -> list:
    """Posterior-weighted directed share per strategy (as process_sim.directed_shares)."""
    def share(x, j):
        return float((x[f'p{j}'] * x[flag]).sum() / max(x[f'p{j}'].sum(), 1e-9))
    mine = s[s.dataset == profile]
    return [round(share(mine, j) if mine[f'p{j}'].sum() >= min_weight else share(s, j), 4)
            for j in range(n_strategies)]


def depths(s: pd.DataFrame, flag: str | None, max_depth: int = 6) -> list:
    d = s[(s[flag] if flag else True) & (s.final_atoms > 0)].final_atoms
    counts = np.bincount(np.minimum(d.astype(int), max_depth), minlength=max_depth + 1)[1:].astype(float)
    return (counts / counts.sum()).round(4).tolist() if counts.sum() else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--steps', type=Path, required=True, help='real-log steps (exploration_logs)')
    ap.add_argument('--null', type=Path, required=True, help='steps from directed_calib (sim_null, sim_G1, ...)')
    ap.add_argument('--fit', type=Path, required=True, help='process_model output (sessions.csv, sim_sessions.csv)')
    ap.add_argument('--extra-sims', type=Path, nargs='*', default=[], help='more simulated steps to label')
    ap.add_argument('--calib-seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4],
                    help='seeds whose random walks set p0 and the thresholds; the rest check the error rate')
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--min-moves', type=int, default=3, help='sessions used to fit beta')
    ap.add_argument('--sensitivity-beta', type=float, default=1.0,
                    help='also label every source with this fixed beta, to show how much beta matters')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.output.exists():
        print(f'{args.output} exists; refusing to overwrite', file=sys.stderr)
        return 1

    sim = moves(pd.read_parquet(args.null))
    sim['seed'] = sim.session.str.split('-').str[0].astype(int)
    calib = sim.seed.isin(args.calib_seeds)
    null = Null(sim[calib & (sim.dataset == 'sim_null')])
    real = moves(pd.read_parquet(args.steps))
    sources = sorted(real.dataset.unique())
    logger.info('%d null walks for calibration; %d real sessions', len(null.walks), len(real))

    # ---- beta: pooled over all sources (for TPC-DS), leave-one-source-out (for each source's labels),
    # in-source (descriptive), and on the simulated families (a check of the estimator)
    fits = {}
    w = equal_weights(real, args.min_moves)
    fits['pooled'] = fit_beta(real, null, w, args.min_moves)
    for src in sources:
        other = (real.dataset != src).to_numpy()
        fits[f'loo:{src}'] = fit_beta(real[other], null, w[other], args.min_moves)
        fits[f'own:{src}'] = fit_beta(real[real.dataset == src], null, min_moves=args.min_moves)
    for fam in sorted(sim.dataset.unique()):
        fits[f'sim:{fam}'] = fit_beta(sim[~calib & (sim.dataset == fam)], null, min_moves=args.min_moves)
    for k, v in fits.items():
        logger.info('beta %s: %.2f (pi %.3f)', k, v[0], v[1])

    # ---- calibration on TPC-DS with the pooled beta: error rate on held-back random walks, detection
    beta_t = fits['pooled'][0]
    thr_t = null.thresholds(beta_t, args.alpha)
    check = sim[~calib].copy()
    for path in args.extra_sims:
        e = moves(pd.read_parquet(path))
        e['dataset'] = e.dataset + '@' + path.parent.name
        check = pd.concat([check, e], ignore_index=True)
    check['directed'] = null.directed(check.n, check.c, beta_t, thr_t)
    check['directed_sens'] = null.directed(check.n, check.c, args.sensitivity_beta,
                                           null.thresholds(args.sensitivity_beta, args.alpha))
    check['bucket'] = np.clip(bucket(check.n), 0, None)
    calib_rows = []
    for fam, g in check.groupby('dataset'):
        calib_rows.append(dict(family=fam, sessions=len(g), with_moves=int((g.n > 0).sum()),
                               directed=round(float(g.directed.mean()), 4),
                               directed_with_moves=round(float(g[g.n > 0].directed.mean()), 4),
                               directed_sens=round(float(g.directed_sens.mean()), 4),
                               excess_lower_bound=round(excess_share(g, null), 4),
                               median_moves=float(g.n.median())))
    by_bucket = check[check.n > 0].pivot_table(index='bucket', columns='dataset', values='directed', aggfunc='mean')
    by_bucket.index = [f'{BUCKETS[i]}+' if i == len(BUCKETS) - 1 else
                       (f'{BUCKETS[i]}' if BUCKETS[i + 1] - BUCKETS[i] == 1 else f'{BUCKETS[i]}-{BUCKETS[i + 1] - 1}')
                       for i in by_bucket.index]
    counts = check[check.n > 0].pivot_table(index='bucket', columns='dataset', values='n', aggfunc='size')

    # ---- real sources: labels under the new rule (leave-one-out beta) and the old one
    fit_sessions = pd.read_csv(args.fit / 'sessions.csv', dtype={'session': str})
    old_null = pd.read_csv(args.fit / 'sim_sessions.csv')
    fit_sessions['directed_old'] = old_rule(fit_sessions, old_null)
    s = real.merge(
        fit_sessions[['dataset', 'session', 'approach', 'directed_old'] +
                     [c for c in fit_sessions if c.startswith('p') and c[1:].isdigit()]],
        on=['dataset', 'session'], how='left')
    s['beta'] = s.dataset.map(lambda d: fits[f'loo:{d}'][0])
    thr = {src: null.thresholds(fits[f'loo:{src}'][0], args.alpha) for src in sources}
    s['llr'] = [null.llr(n, c, b) for n, c, b in zip(s.n, s.c, s.beta)]
    s['directed_lr'] = False
    for src in sources:
        m = s.dataset == src
        s.loc[m, 'directed_lr'] = null.directed(s.loc[m, 'n'], s.loc[m, 'c'], fits[f'loo:{src}'][0], thr[src])
    s['directed_lr'] = s.directed_lr.astype(bool)
    thr_sens = null.thresholds(args.sensitivity_beta, args.alpha)
    s['directed_sens'] = null.directed(s.n, s.c, args.sensitivity_beta, thr_sens)
    s['directed_old'] = s.directed_old.astype('boolean').fillna(False).astype(bool)
    n_strat = sum(1 for c in s if c.startswith('p') and c[1:].isdigit())
    det = check[check.n > 0].assign(b=np.clip(bucket(check[check.n > 0].n), 0, None))
    det_g1 = det[det.dataset == 'sim_G1'].groupby('b').directed.mean()

    table, out = [], {}
    for src in sources:
        g = s[s.dataset == src]
        e = g[g.n > 0]
        mix = np.clip(bucket(e.n), 0, None)
        # what a G1 analyst would score at this source's numbers of moves
        g1_here = float(np.mean([det_g1.get(b, np.nan) for b in mix])) if len(e) else np.nan
        row = dict(source=src, sessions=len(g), with_moves=len(e), median_moves=float(e.n.median()) if len(e) else 0,
                   beta_loo=fits[f'loo:{src}'][0], beta_own=fits[f'own:{src}'][0], pi_own=round(fits[f'own:{src}'][1], 3),
                   lr_share=round(float(g.directed_lr.mean()), 4),
                   lr_share_with_moves=round(float(e.directed_lr.mean()), 4) if len(e) else None,
                   sens_share=round(float(g.directed_sens.mean()), 4),
                   old_share=round(float(g.directed_old.mean()), 4),
                   old_share_scored=round(float(g[g.approach.notna()].directed_old.mean()), 4),
                   both=round(float((g.directed_lr & g.directed_old).mean()), 4),
                   g1_detect_at_these_lengths=round(g1_here, 4),
                   excess_lower_bound=round(excess_share(g, null), 4),
                   lr_no_filter_end=round(float((g.directed_lr & (g.final_atoms == 0)).sum() / max(g.directed_lr.sum(), 1)), 4))
        table.append(row)
        out[src] = dict(beta_loo=fits[f'loo:{src}'][0], threshold=[round(float(x), 4) for x in thr[src]],
                        directed_share=row['lr_share'], directed_share_old=row['old_share'],
                        by_strategy=strategy_shares(s, 'directed_lr', n_strat, src) if n_strat else None,
                        by_strategy_old=strategy_shares(s, 'directed_old', n_strat, src) if n_strat else None,
                        depths=depths(g, 'directed_lr'), depths_old=depths(g, 'directed_old'),
                        depths_all=depths(g, None),
                        depths_approach=depths(g.assign(a=(g.n > 0) & (g.c == g.n)), 'a'),
                        excess_lower_bound=row['excess_lower_bound'])
    table = pd.DataFrame(table)

    args.output.mkdir(parents=True)
    table.to_csv(args.output / 'shares.csv', index=False)
    pd.DataFrame(calib_rows).to_csv(args.output / 'calibration.csv', index=False)
    by_bucket.round(4).to_csv(args.output / 'detection_by_moves.csv')
    s.to_csv(args.output / 'sessions.csv', index=False)
    summary = dict(
        alpha=args.alpha, min_moves=args.min_moves, sensitivity_beta=args.sensitivity_beta, calib_seeds=args.calib_seeds, null_walks=len(null.walks),
        q0=[round(float(q), 4) for q in null.q0],
        buckets=BUCKETS, beta_tpcds=beta_t, thresholds_tpcds=[round(float(x), 4) for x in thr_t],
        fits={k: dict(beta=v[0], pi=round(v[1], 4), ll=round(v[2], 3)) for k, v in fits.items()},
        calibration=calib_rows, sources=out,
        note='depths: P(depth = 1..6+) of directed sessions that end with a filter (depths_all: of all sessions '
             'that end with a filter; depths_approach: of sessions whose every move was closer); excess_lower_bound: '
             'lower bound on the share of sessions with moves that are not random walks (excess_share); by_strategy: posterior-weighted '
             'directed share of each pooled-model strategy (profile sessions, other sources where it has under 10)')
    (args.output / 'directed.json').write_text(json.dumps(summary, indent=1))
    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print(pd.DataFrame(calib_rows).to_string())
        print(by_bucket.round(3).to_string())
        print(counts.to_string())
        print(table.to_string())
        print(json.dumps({k: dict(beta=v[0], pi=round(v[1], 3)) for k, v in fits.items()}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
