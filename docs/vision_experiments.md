# Destination-recovery benchmark (vision paper)

Tests whether a scorer can anticipate **where an exploration trajectory is
heading**. Targets are generator-owned destinations, not human-interest
judgements. Module: `src/query_data_predictor/destination_benchmark.py`.
This replaces the earlier `vision_diagnostics` suite.

## Run

```sh
uv sync --frozen
PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/mpl \
  .venv/bin/python -m query_data_predictor.destination_benchmark \
  --output artifacts/destination-v2 --seeds 100 101 102 103 104 105 106 107 108 109
```

- Seeds 100–109 are the reported, held-out seeds; 0–9 were development seeds.
  Seed 999 is used by tests only.
- `PYTHONHASHSEED=0` is required for exact reproduction: rule ordering, and so
  tie-breaking, depends on string hashing. With it set, re-running saved
  sessions reproduces identical selections (checked on sessions from before
  and after a resume).
- Sessions are checkpointed in `sessions/` as they finish, and re-running the
  same command resumes from them. Each method has a 300 s budget per session;
  exceeding it records `TimeBudgetExceeded` and the remaining probes count as
  misses. In the reported run no method hit the budget.
- Output directories are never overwritten. `--resummarize` rebuilds CSVs,
  tables and the figures from an existing `predictions.json`, or from
  `predictions.json.gz` if only the compressed file is present. The reported
  run ships as `artifacts/destination-v2/predictions.json.gz` (the README shows
  how to regenerate Tables 3–4 and Figure 2 from it). Figure PDFs carry no
  creation date, so regenerated files compare equal byte for byte.
- Subsets for quick checks: `--kinds`, `--conditions`, `--exposures`,
  `--methods`, `--workers`.
- No database is needed. Every table is regenerated deterministically from
  its seed and written to `tables/table_seed{n}.csv`. `manifest.json` records
  each table's SHA-256, the configs, source hash and environment.

If `psycopg2` fails to build (no `pg_config`), use
`uv sync --frozen --no-install-package psycopg2` and
`uv pip install --python .venv/bin/python psycopg2-binary==2.9.10`.

## Design

**Table.** 12,000 rows; categorical `region`, `category`, `priority`,
`ship_mode`, `channel` (`channel` is never part of a destination) and numeric
`price` (lognormal). Six planted destinations, two per kind. Each lives in a
distinct (region, category) context:

| Kind | Contexts (shared region) | Planted as | Extension (target rows) |
|---|---|---|---|
| Structural | Asia×Technology, Asia×Healthcare | P(priority=URGENT) raised to ≈.87 in context | context ∧ URGENT |
| Distributional | Europe×Finance, Europe×Retail | 25% of context prices ×4 (heavy tail) | context ∧ price > q.99 of untouched prices |
| Compositional | America×Automotive, America×Technology | ship_mode determines priority (AIR→URGENT, SEA→LOW, RAIL→STANDARD, p=.9); the priority marginal stays roughly uniform | context ∧ conforming (mode, priority) |
| Shared (v2) | Middle East×Finance (one context for both) | 0: P(URGENT) raised (45% set URGENT); 1: 30% of prices ×4 | 0: context ∧ URGENT; 1: context ∧ price > threshold |

The shared pair was added after MDI was designed. Only the pattern step
distinguishes its destinations, so recognising the context gives no advantage.
Its extensions can overlap in the table; the panel draws only exclusive rows.

Extensions are defined from observable values only.

**Evaluation result (panel).** For each kind, 100 rows: for both destinations,
15 exclusive extension rows and 10 in-context rows matching neither extension,
plus 50 background rows from outside both contexts (which may contain the
other kinds' destinations as distractors). Both target directions share the
identical panel. Chance precision = .15. The *context ceiling* (expected
precision of ranking the active context first in random order) is .6, or .3
for the shared pair; it is recorded per probe as `context_ceiling`.

**Trajectories** (8 selection queries, each `LIMIT 200` via seeded sampling):

- *clear*: region → context (distinguishing step 2) → pattern → revisits.
- *ambiguous*: five region-level steps (consistent with both destinations)
  before the context step at step 6.
- *detour*: as clear, with steps 4 and 7 replaced by steps towards the
  competing destination.
- *switch*: steps 2–4 go towards the competitor, 5–8 towards the target; the
  active destination changes after step 4.
- *null*: region-level steps only; the distinguishing category never appears,
  and paired histories are identical. Target contrast must average zero.

Pattern steps: structural `priority=URGENT`; distributional `price > threshold`;
compositional `ship_mode=AIR` then `ship_mode=SEA`. Revisits add `channel`
filters.

**Exposure.** *holdout*: panel entities are excluded from every trajectory
result, which tests transfer of destination evidence to unseen rows.
*exposed*: no exclusion, so containment overlap occurs naturally and tuple
recurrence can exploit it.

**Probes.** Before any step (probe 0) and after each step (1–8), a deep copy
of the model scores the panel. Probes never enter history. Primary budget
k=10; the final probe also scores k=5 and 25.

**Methods.**

- *MDI (revised)*, the main model: α=.4 association, β=.4 attribute-level
  diversity, γ=.2 novelty. Each component is rank-normalised per scoring call.
  Numeric columns use equal-frequency bins (5). Attribute-level diversity
  weights each attribute by how concentrated its decayed session distribution
  is (Shannon evenness, Simpson, Gini, Berger–Parker, McIntosh) and scores a
  row by the session share of its values. This replaces the original summary
  component: the summariser produced fully generalised summaries that matched
  every row, so that component was constant.
- *Naive MDI* (`mdi_original`): the same three kinds of evidence summed on
  their raw scales, with summary-level diversity and equal-width bins.
- Ablations: association only; *MDI + delta* and *delta only* (result-delta
  signal: decayed log-gain of attribute values on steps that narrow that
  attribute; excluded from the main model because incidental narrowing, such
  as `channel` filters, distracts it); MDI with no history (fresh model at
  every probe); no decay; decay .2 (rule, summary and delta decay).
- *MDI, no novelty* (γ=0, α=β=.5).
- History baselines (v2), result-only: **competing models** (adapted from
  Monadjemi et al. 2021: Bayesian model selection over attribute subsets of
  size ≤2 plus a uniform model; Dirichlet-smoothed decayed value counts,
  decay .9; each result is one observation via the per-row mean
  log-likelihood; candidates ranked by the posterior predictive) and **value
  profile** (sum over attributes of the decayed session share of the row's
  value, decay .1; MDI's D without concentration weights). Both bin price at
  the quintiles of the first observed result: equal-frequency bins over the
  pooled history would make its price distribution uniform and hide
  concentration.
- **Context oracle**: told the active context; ranks in-context rows first in
  random order. Measures what recognising the context alone achieves.
- References: tuple recurrence; **predicate match** (query-aware: decayed
  weights of the predicates used; the only method that reads queries, so it
  measures what query-agnosticism costs); frequency, similarity, clustering,
  random. Sampling is omitted: on these inputs its ranking is a candidate-order
  artefact.

All new MDI options are config flags (`normalize_components`,
`diversity_mode`, `delta_weight`, `delta_decay_rate`, `narrowing_margin`). Their
defaults reproduce the original model.

**Seeds.** Development seeds 0–9 were run before the MDI revision
(`artifacts/destination-dev`) and used to diagnose it. The revision was
designed using one development seed. Reported results use held-out seeds
100–109 (`artifacts/destination`).

## Outputs

- `predictions.json`: one record per session × method × probe × budget, with
  selected IDs, active destination, precision, competitor precision, chance and
  errors.
- `per_seed.csv`: averaged over the two paired target directions per seed.
- `curves.csv`: precision@k and target contrast against probe, with
  descriptive 95% t-intervals over seeds.
- `earliness.csv`, `earliness_per_seed.csv`: paired earliness = first probe
  from which, for **both** target directions on the same panel, precision@10
  reaches a threshold and exceeds precision on the competing destination (9 if
  never). Two levels: *context* (threshold 2× chance) and *pattern*
  (threshold midway between the context ceiling and 1). *Lag* = earliness −
  distinguishing step (first step whose query differs between the paired
  directions; for switch, the first such step after the switch); averaged over
  seeds that qualify, with `*qualified` giving the share that do.
  History-free rankings and Null cannot qualify.
- `paired_differences.csv`: MDI minus baselines at the final probe.
- `final_precision_table.tex`, `earliness_table.tex`, `recovery_curves.pdf/png`
  (holdout exposure; colour-blind-safe palette).

**MDI novelty fix (v2).** Novelty is now 1/log(2 + f) for every value. The
earlier code scored unseen values 1.0 and a value seen once 1/log 2 ≈ 1.44,
so it was not monotone. No other setting changed and nothing was retuned.

Intervals are descriptive, not significance tests. For *switch*, the
generic earliness value includes the four pre-switch steps.

## Checks

```sh
.venv/bin/python -m pytest tests/test_destination_benchmark.py -q
```

Covers determinism, planted signal and disjoint extensions, paired panels,
holdout exclusion, switch labels, null construction, probes leaving model state
unchanged, reference models, precision validation and earliness.

Package locally with `python3 tools/package_vision.py`; nothing is uploaded.

## Scientific limits

Trajectories are scripted selection sequences, not simulated analysts or
natural SQL. Destinations, their strength and their extensions are stipulated.
No human-interest or user-benefit claim follows from these results.
