# Expensive-track measurement

Commit c43c199; run 36535045456; 144 unit(s); missing 0, failed 0, unreadable files 0.
Virtual clock: async policy, lognormal durations (sigma 0.5), common random numbers per cell (the i-th dispatch takes the same time for every strategy); `aocc_time` over the horizon budget/q mean durations.
Battery seed (the problem instances; the base seeds move only the optimisers' and the durations' streams): `free-20260928` 20260928 (not the default battery).

**How to read this.**
- Pre-declared: the headline spec is `Blocks_warm_CMAES_JSO`; the other panobbgo specs are secondary.  The headline metric is AOCC at q = 1 and `aocc_time` at q > 1; tables are sorted by it.
- Δ = panobbgo spec − reference: the mean over seeds of the per-seed instance-mean delta, t-CI95 over seeds, wins/seeds.  A crashed run scores 0 on both metrics; a run cut by a wall-clock deadline (none is set in this workflow) would keep its scores up to the cut; an `EndedEarly` run is scored on its short trace and is not an error.
- Every mean and Δ of a cell is taken on its *common runs*: the (seed, instance) keys present for the headline spec and every pool member (each pair on its intersection with them).  `n` counts them against the plan; a cell below the plan is flagged.  A missing unit shrinks n, it does not exclude a baseline.
- *Pool best*: the best external of a pool fixed per (preset, dim, budget) — the externals present, run in every q cell with no crashed run — so the reference does not change with q because a baseline is missing at some q.  SMAC (q = 1 only) and baselines left out of some cells are reference rows.
- The pool's best is a selected maximum over several baselines, which favours the baseline side.
- Multiplicity: many cells, specs and baselines are compared.  Only the headline set (`Blocks_warm_CMAES_JSO` vs the pool's best, per cell, on the headline metric) is Holm-adjusted (p_holm); every other CI is unadjusted and descriptive.  With 5 seeds, wins/5 alone cannot be significant (5/5 has p = 0.0625 two-sided in a sign test).
- The CIs are over optimizer seeds and conditional on the fixed instances: they do not generalize over problem instances beyond the 3 per family.
- `n/planned` counts seeds against the plan; `!` marks a strategy missing some (seed, instance) run.
- *Best other panobbgo*: the best secondary panobbgo spec of the cell (the opt-in candidates of the `trq` group too, when its units are aggregated here), with its Δ vs the pool best.  The table without the ellipsoid family and the table of the secondary specs against `Blocks_warm_CMAES_JSO` are descriptive: read them next to the headline, not instead of it.

FP environments (per shard): 80ee2a0090c4: 13 shard(s).  Comparisons across jobs are ordinary samples; the environment is reproducibility metadata.

## Headline

| cell | metric | n (runs/plan) | pool best | Blocks_warm_CMAES_JSO | Δ [CI95] wins | p | p_holm | best other panobbgo | errors pb/ext | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| free-20260928/d2/b100/q1 | aocc | 180/180 | – | – | – | – | – | RoundRobin_TRQ_fa 0.539 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d2/b100/q4 | aocc_time | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.487 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d2/b100/q16 | aocc_time | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.391 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d2/b100/q64 | aocc_time | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.237 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d5/b100/q1 | aocc | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.356 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d5/b100/q4 | aocc_time | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.318 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d5/b100/q16 | aocc_time | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.260 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d5/b100/q64 | aocc_time | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.218 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d10/b100/q1 | aocc | 180/180 | – | – | – | – | – | RoundRobin_TRQ_r05 0.238 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d10/b100/q4 | aocc_time | 180/180 | – | – | – | – | – | Blocks_warm_CMAES_JSO_TRQ 0.207 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d10/b100/q16 | aocc_time | 180/180 | – | – | – | – | – | Blocks_warm_CMAES_JSO_TRQ 0.126 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |
| free-20260928/d10/b100/q64 | aocc_time | 180/180 | – | – | – | – | – | Blocks_warm_CMAES_JSO_TRQ 0.053 – | 0/0 | empty pool: no external ran in this cell (panobbgo specs only) |

## Without the ellipsoid family (descriptive)

The headline table on the common runs minus the ellipsoid instances: the one exactly quadratic family, which a quadratic model solves exactly and which can decide a family mean on its own (DISCOVERY §66).  The pool is the cell's; its best is re-selected on these runs.  **Descriptive**: unadjusted, not part of the Holm family above, which stays over all families.

| cell | metric | n (runs) | pool best | Blocks_warm_CMAES_JSO | Δ [CI95] wins | best other panobbgo |
|---|---|---|---|---|---|---|
| free-20260928/d2/b100/q1 | aocc | 144 | – | – | – | RoundRobin_TRQ_fa 0.432 – |
| free-20260928/d2/b100/q4 | aocc_time | 144 | – | – | – | RoundRobin_TRQ_r05 0.373 – |
| free-20260928/d2/b100/q16 | aocc_time | 144 | – | – | – | RoundRobin_TRQ_r05 0.272 – |
| free-20260928/d2/b100/q64 | aocc_time | 144 | – | – | – | RoundRobin_TRQ_r05 0.157 – |
| free-20260928/d5/b100/q1 | aocc | 144 | – | – | – | RoundRobin_TRQ_r05 0.246 – |
| free-20260928/d5/b100/q4 | aocc_time | 144 | – | – | – | RoundRobin_TRQ_r05 0.188 – |
| free-20260928/d5/b100/q16 | aocc_time | 144 | – | – | – | Blocks_warm_CMAES_JSO_TRQ 0.130 – |
| free-20260928/d5/b100/q64 | aocc_time | 144 | – | – | – | RoundRobin_TRQ_r05 0.085 – |
| free-20260928/d10/b100/q1 | aocc | 144 | – | – | – | RoundRobin_TRQ_r05 0.120 – |
| free-20260928/d10/b100/q4 | aocc_time | 144 | – | – | – | Blocks_warm_CMAES_JSO_dimbudget 0.105 – |
| free-20260928/d10/b100/q16 | aocc_time | 144 | – | – | – | Blocks_warm_CMAES_JSO_dimbudget 0.076 – |
| free-20260928/d10/b100/q64 | aocc_time | 144 | – | – | – | Blocks_warm_CMAES_JSO_dimbudget 0.051 – |

## Variants − their base spec (same RNG streams, descriptive)

Every panobbgo spec that draws another spec's RNG streams (its `seed_name`) against that spec, paired over seeds on the cell's common runs, in the format of the table above: the delta carries only the variant's option (e.g. `RoundRobin_TRQ_r05`, `RoundRobin_TRQ_fa`, `RoundRobin_TRQ_aware` − `RoundRobin_TRQ`).  Variants of `Blocks_warm_CMAES_JSO` are in the table above.  *equal*: a variant is identical where its option does not act (a `failure_aware` arm on a run without failures) — on the same FP class, `(FP)` marks pairs across two.  **Descriptive**: unadjusted, not part of the Holm family.  `RoundRobin_TRQ` is nearly seed-invariant at q = 1 (box-centre start): there the CI is the variant's own seed spread on fixed instances.

| cell | spec | base | n (pairs) | metric | Δ metric [CI95] wins | Δ AOCC [CI95] wins | equal |
|---|---|---|---|---|---|---|---|
| free-20260928/d2/b100/q1 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q1 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q1 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc | -0.067 [-0.078,-0.055] 0/12 | -0.067 [-0.078,-0.055] 0/12 | 0/180 |
| free-20260928/d2/b100/q4 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q4 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q4 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | +0.034 [+0.006,+0.062] 9/12 | +0.036 [+0.007,+0.064] 9/12 | 0/180 |
| free-20260928/d2/b100/q16 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q16 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q16 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | +0.043 [+0.017,+0.070] 10/12 | +0.044 [+0.017,+0.072] 10/12 | 0/180 |
| free-20260928/d2/b100/q64 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q64 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d2/b100/q64 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | +0.093 [+0.082,+0.105] 12/12 | +0.102 [+0.089,+0.115] 12/12 | 0/180 |
| free-20260928/d5/b100/q1 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d5/b100/q1 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d5/b100/q1 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc | +0.050 [+0.050,+0.050] 12/12 | +0.050 [+0.050,+0.050] 12/12 | 0/180 |
| free-20260928/d5/b100/q4 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d5/b100/q4 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d5/b100/q4 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | +0.011 [-0.007,+0.029] 9/12 | +0.011 [-0.007,+0.029] 9/12 | 0/180 |
| free-20260928/d5/b100/q16 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 179/180 (+1 at 0) |
| free-20260928/d5/b100/q16 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 179/180 (+1 at 0) |
| free-20260928/d5/b100/q16 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | +0.022 [-0.003,+0.048] 10/12 | +0.023 [-0.003,+0.049] 10/12 | 0/180 |
| free-20260928/d5/b100/q64 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 168/180 (+12 at 0) |
| free-20260928/d5/b100/q64 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 168/180 (+12 at 0) |
| free-20260928/d5/b100/q64 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | +0.081 [+0.059,+0.102] 12/12 | +0.083 [+0.061,+0.106] 12/12 | 0/180 (+2 at 0) |
| free-20260928/d10/b100/q1 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d10/b100/q1 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 180/180 |
| free-20260928/d10/b100/q1 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc | +0.090 [+0.090,+0.090] 12/12 | +0.090 [+0.090,+0.090] 12/12 | 0/180 |
| free-20260928/d10/b100/q4 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 169/180 (+11 at 0) |
| free-20260928/d10/b100/q4 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 169/180 (+11 at 0) |
| free-20260928/d10/b100/q4 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | -0.003 [-0.030,+0.023] 4/12 | -0.003 [-0.030,+0.024] 4/12 | 0/180 (+4 at 0) |
| free-20260928/d10/b100/q16 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 129/180 (+51 at 0) |
| free-20260928/d10/b100/q16 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 129/180 (+51 at 0) |
| free-20260928/d10/b100/q16 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | -0.009 [-0.041,+0.022] 7/12 | -0.010 [-0.042,+0.022] 7/12 | 0/180 (+20 at 0) |
| free-20260928/d10/b100/q64 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 99/180 (+81 at 0) |
| free-20260928/d10/b100/q64 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 180 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 99/180 (+81 at 0) |
| free-20260928/d10/b100/q64 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 180 | aocc_time | -0.011 [-0.032,+0.010] 7/12 | -0.012 [-0.034,+0.010] 7/12 | 0/180 (+60 at 0) |

## Per family: Blocks_warm_CMAES_JSO − pool best (headline metric)

Δ per family (paired over seeds on that family's instances); the roadmap claim is *never much worse on any class*, so read the minimum of each row.

| cell | ackley | ellipsoid | rastrigin | rosenbrock | sharp_ridge |
|---|---|---|---|---|---|
| free-20260928/d2/b100/q1 | – | – | – | – | – |
| free-20260928/d2/b100/q4 | – | – | – | – | – |
| free-20260928/d2/b100/q16 | – | – | – | – | – |
| free-20260928/d2/b100/q64 | – | – | – | – | – |
| free-20260928/d5/b100/q1 | – | – | – | – | – |
| free-20260928/d5/b100/q4 | – | – | – | – | – |
| free-20260928/d5/b100/q16 | – | – | – | – | – |
| free-20260928/d5/b100/q64 | – | – | – | – | – |
| free-20260928/d10/b100/q1 | – | – | – | – | – |
| free-20260928/d10/b100/q4 | – | – | – | – | – |
| free-20260928/d10/b100/q16 | – | – | – | – | – |
| free-20260928/d10/b100/q64 | – | – | – | – | – |

### free-20260928/d2/b100/q1 (headline: aocc)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ | 12/12 | 0.539 | 0.538 |  | 0 | 0.4 |
| RoundRobin_TRQ_fa | 12/12 | 0.539 | 0.538 |  | 0 | 0.4 |
| RoundRobin_TRQ_aware | 12/12 | 0.539 | 0.538 |  | 0 | 0.4 |
| RoundRobin_TRQ_r05 | 12/12 | 0.472 | 0.471 |  | 0 | 0.3 |
| RoundRobin_COBYQA | 12/12 | 0.463 | 0.462 |  | 0 | 1.7 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.460 | 0.459 |  | 0 | 0.3 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.220 | 0.219 |  | 0 | 0.2 |

### free-20260928/d2/b100/q4 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.492 | 0.487 |  | 0 | 0.4 |
| RoundRobin_TRQ | 12/12 | 0.456 | 0.453 |  | 0 | 0.6 |
| RoundRobin_TRQ_fa | 12/12 | 0.456 | 0.453 |  | 0 | 0.6 |
| RoundRobin_TRQ_aware | 12/12 | 0.456 | 0.453 |  | 0 | 0.6 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.408 | 0.404 |  | 0 | 0.3 |
| RoundRobin_COBYQA | 12/12 | 0.463 | 0.285 |  | 0 | 1.6 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.216 | 0.214 |  | 0 | 0.2 |

### free-20260928/d2/b100/q16 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.406 | 0.391 |  | 0 | 1.0 |
| RoundRobin_TRQ | 12/12 | 0.362 | 0.347 |  | 0 | 1.1 |
| RoundRobin_TRQ_fa | 12/12 | 0.362 | 0.347 |  | 0 | 1.1 |
| RoundRobin_TRQ_aware | 12/12 | 0.362 | 0.347 |  | 0 | 1.1 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.341 | 0.327 |  | 0 | 0.4 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.173 | 0.165 |  | 0 | 0.2 |
| RoundRobin_COBYQA | 12/12 | 0.463 | 0.097 |  | 0 | 2.1 |

### free-20260928/d2/b100/q64 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.285 | 0.237 |  | 0 | 1.0 |
| RoundRobin_TRQ | 12/12 | 0.183 | 0.143 |  | 0 | 1.1 |
| RoundRobin_TRQ_fa | 12/12 | 0.183 | 0.143 |  | 0 | 1.2 |
| RoundRobin_TRQ_aware | 12/12 | 0.183 | 0.143 |  | 0 | 1.1 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.189 | 0.141 |  | 0 | 0.2 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.136 | 0.109 |  | 0 | 0.1 |
| RoundRobin_COBYQA | 12/12 | 0.463 | 0.030 |  | 0 | 1.7 |

### free-20260928/d5/b100/q1 (headline: aocc)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.356 | 0.356 |  | 0 | 1.2 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.307 | 0.307 |  | 0 | 0.6 |
| RoundRobin_TRQ | 12/12 | 0.306 | 0.306 |  | 0 | 1.3 |
| RoundRobin_TRQ_fa | 12/12 | 0.306 | 0.306 |  | 0 | 1.2 |
| RoundRobin_TRQ_aware | 12/12 | 0.306 | 0.306 |  | 0 | 1.2 |
| RoundRobin_COBYQA | 12/12 | 0.181 | 0.181 |  | 0 | 1.9 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.128 | 0.128 |  | 0 | 0.3 |

### free-20260928/d5/b100/q4 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.319 | 0.318 |  | 0 | 2.1 |
| RoundRobin_TRQ | 12/12 | 0.308 | 0.307 |  | 0 | 2.6 |
| RoundRobin_TRQ_fa | 12/12 | 0.308 | 0.307 |  | 0 | 2.6 |
| RoundRobin_TRQ_aware | 12/12 | 0.308 | 0.307 |  | 0 | 2.5 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.288 | 0.287 |  | 0 | 1.0 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.115 | 0.115 |  | 0 | 0.5 |
| RoundRobin_COBYQA | 12/12 | 0.181 | 0.080 |  | 0 | 2.9 |

### free-20260928/d5/b100/q16 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.264 | 0.260 |  | 0 | 1.4 |
| RoundRobin_TRQ | 12/12 | 0.241 | 0.238 |  | 0 | 1.5 |
| RoundRobin_TRQ_fa | 12/12 | 0.241 | 0.238 |  | 0 | 1.6 |
| RoundRobin_TRQ_aware | 12/12 | 0.241 | 0.238 |  | 0 | 1.5 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.222 | 0.215 |  | 0 | 0.6 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.101 | 0.097 |  | 0 | 0.3 |
| RoundRobin_COBYQA | 12/12 | 0.181 | 0.033 |  | 0 | 1.8 |

### free-20260928/d5/b100/q64 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.232 | 0.218 |  | 0 | 1.8 |
| RoundRobin_TRQ | 12/12 | 0.149 | 0.137 |  | 0 | 2.2 |
| RoundRobin_TRQ_fa | 12/12 | 0.149 | 0.137 |  | 0 | 2.3 |
| RoundRobin_TRQ_aware | 12/12 | 0.149 | 0.137 |  | 0 | 2.2 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.159 | 0.128 |  | 0 | 0.6 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.062 | 0.054 |  | 0 | 0.3 |
| RoundRobin_COBYQA | 12/12 | 0.181 | 0.020 |  | 0 | 2.4 |

### free-20260928/d10/b100/q1 (headline: aocc)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.238 | 0.238 |  | 0 | 4.0 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.235 | 0.235 |  | 0 | 2.0 |
| RoundRobin_TRQ | 12/12 | 0.148 | 0.147 |  | 0 | 3.7 |
| RoundRobin_TRQ_fa | 12/12 | 0.148 | 0.147 |  | 0 | 3.7 |
| RoundRobin_TRQ_aware | 12/12 | 0.148 | 0.147 |  | 0 | 3.6 |
| RoundRobin_COBYQA | 12/12 | 0.089 | 0.089 |  | 0 | 3.8 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.083 | 0.083 |  | 0 | 0.7 |

### free-20260928/d10/b100/q4 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.207 | 0.207 |  | 0 | 2.1 |
| RoundRobin_TRQ | 12/12 | 0.142 | 0.142 |  | 0 | 3.5 |
| RoundRobin_TRQ_fa | 12/12 | 0.142 | 0.142 |  | 0 | 3.6 |
| RoundRobin_TRQ_aware | 12/12 | 0.142 | 0.142 |  | 0 | 3.5 |
| RoundRobin_TRQ_r05 | 12/12 | 0.139 | 0.139 |  | 0 | 3.8 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.085 | 0.084 |  | 0 | 0.7 |
| RoundRobin_COBYQA | 12/12 | 0.089 | 0.054 |  | 0 | 3.8 |

### free-20260928/d10/b100/q16 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.129 | 0.126 |  | 0 | 1.8 |
| RoundRobin_TRQ | 12/12 | 0.105 | 0.104 |  | 0 | 4.1 |
| RoundRobin_TRQ_fa | 12/12 | 0.105 | 0.104 |  | 0 | 4.1 |
| RoundRobin_TRQ_aware | 12/12 | 0.105 | 0.104 |  | 0 | 4.0 |
| RoundRobin_TRQ_r05 | 12/12 | 0.096 | 0.095 |  | 0 | 3.9 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.063 | 0.061 |  | 0 | 0.8 |
| RoundRobin_COBYQA | 12/12 | 0.089 | 0.032 |  | 0 | 3.6 |

### free-20260928/d10/b100/q64 (headline: aocc_time)

Pool: (empty).  Pool best: AOCC –, aocc_time –.  Planned 7 strategies, present 7.

| strategy | seeds | AOCC | aocc_time |  | errors | s/run |
|---|---|---|---|---|---|
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.069 | 0.053 |  | 0 | 1.0 |
| RoundRobin_TRQ | 12/12 | 0.052 | 0.051 |  | 0 | 3.4 |
| RoundRobin_TRQ_fa | 12/12 | 0.052 | 0.051 |  | 0 | 3.6 |
| RoundRobin_TRQ_aware | 12/12 | 0.052 | 0.051 |  | 0 | 3.4 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.048 | 0.041 |  | 0 | 0.5 |
| RoundRobin_TRQ_r05 | 12/12 | 0.041 | 0.039 |  | 0 | 3.1 |
| RoundRobin_COBYQA | 12/12 | 0.089 | 0.019 |  | 0 | 2.8 |
