# Expensive-track measurement

Commit c43c199; run 36535041375; 490 unit(s); missing 2, failed 0, unreadable files 0.
Virtual clock: async policy, lognormal durations (sigma 0.5), common random numbers per cell (the i-th dispatch takes the same time for every strategy); `aocc_time` over the horizon budget/q mean durations.
Battery seed (the problem instances; the base seeds move only the optimisers' and the durations' streams): `failure-20260928` 20260928 (not the default battery).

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

FP environments (per shard): 80ee2a0090c4: 155 shard(s).  Comparisons across jobs are ordinary samples; the environment is reproducibility metadata.

## Headline

| cell | metric | n (runs/plan) | pool best | Blocks_warm_CMAES_JSO | Δ [CI95] wins | p | p_holm | best other panobbgo | errors pb/ext | flags |
|---|---|---|---|---|---|---|---|---|---|---|
| failure-20260928/d2/b100/q1 | aocc | 144/144 | PyBOBYQA (sequential) 0.246 (12/12) | 0.170 (12/12) | -0.075 [-0.096,-0.055] 0/12 | 0.000 | 0.000 | RoundRobin_TRQ_aware 0.505 +0.259 [+0.235,+0.283] 12/12 | 0/0 |  |
| failure-20260928/d2/b100/q4 | aocc_time | 144/144 | BoTorch_qLogEI 0.142 (12/12) | 0.168 (12/12) | +0.025 [+0.014,+0.036] 12/12 | 0.000 | 0.002 | RoundRobin_TRQ_r05 0.457 +0.315 [+0.286,+0.343] 12/12 | 0/0 |  |
| failure-20260928/d2/b100/q16 | aocc_time | 144/144 | BoTorch_qLogEI 0.120 (12/12) | 0.143 (12/12) | +0.023 [+0.013,+0.034] 12/12 | 0.001 | 0.002 | RoundRobin_TRQ_r05 0.328 +0.208 [+0.189,+0.228] 12/12 | 0/0 |  |
| failure-20260928/d2/b100/q64 | aocc_time | 144/144 | Optuna_TPE 0.087 (12/12) | 0.097 (12/12) | +0.010 [+0.003,+0.017] 10/12 | 0.011 | 0.022 | RoundRobin_TRQ_r05 0.207 +0.120 [+0.111,+0.129] 12/12 | 0/0 |  |
| failure-20260928/d5/b100/q1 | aocc | 144/144 | PyBOBYQA (sequential) 0.086 (12/12) | 0.074 (12/12) | -0.012 [-0.023,-0.001] 4/12 | 0.039 | 0.039 | RoundRobin_TRQ_aware 0.293 +0.208 [+0.197,+0.218] 12/12 | 0/0 |  |
| failure-20260928/d5/b100/q4 | aocc_time | 144/144 | TuRBO1 0.057 (12/12) | 0.067 (12/12) | +0.010 [+0.003,+0.017] 11/12 | 0.006 | 0.019 | RoundRobin_TRQ_r05 0.279 +0.222 [+0.192,+0.252] 12/12 | 0/0 |  |
| failure-20260928/d5/b100/q16 | aocc_time | 144/144 | Optuna_TPE 0.039 (12/12) | 0.055 (12/12) | +0.016 [+0.013,+0.019] 12/12 | 0.000 | 0.000 | RoundRobin_TRQ_aware 0.233 +0.194 [+0.173,+0.214] 12/12 | 0/0 |  |
| failure-20260928/d5/b100/q64 | aocc_time | 144/144 | Optuna_TPE 0.020 (12/12) | 0.028 (12/12) | +0.009 [+0.006,+0.012] 11/12 | 0.000 | 0.000 | RoundRobin_TRQ_r05 0.183 +0.163 [+0.145,+0.181] 12/12 | 0/0 |  |

## Without the ellipsoid family (descriptive)

The headline table on the common runs minus the ellipsoid instances: the one exactly quadratic family, which a quadratic model solves exactly and which can decide a family mean on its own (DISCOVERY §66).  The pool is the cell's; its best is re-selected on these runs.  **Descriptive**: unadjusted, not part of the Holm family above, which stays over all families.

| cell | metric | n (runs) | pool best | Blocks_warm_CMAES_JSO | Δ [CI95] wins | best other panobbgo |
|---|---|---|---|---|---|---|
| failure-20260928/d2/b100/q1 | aocc | 108 | TuRBO1 0.222 | 0.193 | -0.028 [-0.049,-0.007] 3/12 | RoundRobin_TRQ_aware 0.365 +0.143 [+0.120,+0.166] 12/12 |
| failure-20260928/d2/b100/q4 | aocc_time | 108 | Optuna_TPE 0.174 | 0.189 | +0.015 [+0.002,+0.028] 8/12 | RoundRobin_TRQ_r05 0.314 +0.139 [+0.098,+0.181] 12/12 |
| failure-20260928/d2/b100/q16 | aocc_time | 108 | Optuna_TPE 0.151 | 0.169 | +0.019 [+0.002,+0.036] 8/12 | Blocks_warm_CMAES_JSO_TRQ 0.190 +0.039 [+0.020,+0.058] 10/12 |
| failure-20260928/d2/b100/q64 | aocc_time | 108 | Optuna_TPE 0.112 | 0.124 | +0.012 [+0.003,+0.021] 10/12 | RoundRobin_TRQ 0.135 +0.023 [+0.016,+0.029] 12/12 |
| failure-20260928/d5/b100/q1 | aocc | 108 | PyBOBYQA (sequential) 0.099 | 0.097 | -0.002 [-0.016,+0.012] 7/12 | RoundRobin_COBYQA 0.206 +0.107 [+0.093,+0.122] 12/12 |
| failure-20260928/d5/b100/q4 | aocc_time | 108 | TuRBO1 0.076 | 0.087 | +0.011 [+0.002,+0.021] 9/12 | RoundRobin_TRQ_r05 0.145 +0.069 [+0.047,+0.092] 12/12 |
| failure-20260928/d5/b100/q16 | aocc_time | 108 | Optuna_TPE 0.052 | 0.073 | +0.021 [+0.016,+0.025] 12/12 | RoundRobin_TRQ_r05 0.088 +0.036 [+0.028,+0.043] 12/12 |
| failure-20260928/d5/b100/q64 | aocc_time | 108 | Optuna_TPE 0.026 | 0.037 | +0.011 [+0.007,+0.015] 11/12 | RoundRobin_TRQ_r05 0.051 +0.025 [+0.019,+0.031] 12/12 |

## Secondary panobbgo specs − Blocks_warm_CMAES_JSO (descriptive)

Every other panobbgo spec (the opt-in candidates of the `trq` group too) against `Blocks_warm_CMAES_JSO`, paired over seeds on the cell's common runs, on the headline metric and on AOCC (at q = 1 they are the same).  This is where an opt-in candidate is judged against the spec it would replace or join.  *equal*: pairs with exactly equal, nonzero headline-metric values (ties at 0 are shown apart, `+k at 0`); it means something only for a variant sharing the headline's `seed_name` (`Blocks_warm_CMAES_JSO_dimbudget`, `RegimeGate_oracle`), which is identical where its option does not act — on the same FP class: `(FP)` marks pairs across two FP classes, where equal runs may differ in the last bits.  **Descriptive**: unadjusted, not part of the Holm family.  The `RoundRobin_TRQ` specs are nearly seed-invariant at q = 1 (box-centre start), so their q = 1 CIs carry little.

| cell | spec | group | n (pairs) | metric | Δ metric [CI95] wins | Δ AOCC [CI95] wins | equal |
|---|---|---|---|---|---|---|---|
| failure-20260928/d2/b100/q1 | RegimeGate_oracle | core | 144 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 143/144 (+1 at 0) |
| failure-20260928/d2/b100/q1 | RoundRobin_CMAES | core | 144 | aocc | -0.022 [-0.032,-0.012] 1/12 | -0.022 [-0.032,-0.012] 1/12 | 0/144 |
| failure-20260928/d2/b100/q1 | RoundRobin_Random | core | 144 | aocc | -0.071 [-0.086,-0.057] 0/12 | -0.071 [-0.086,-0.057] 0/12 | 0/144 |
| failure-20260928/d2/b100/q1 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc | +0.239 [+0.221,+0.258] 12/12 | +0.239 [+0.221,+0.258] 12/12 | 0/144 |
| failure-20260928/d2/b100/q1 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 143/144 (+1 at 0) |
| failure-20260928/d2/b100/q1 | RoundRobin_COBYQA | trq | 144 | aocc | +0.204 [+0.193,+0.215] 12/12 | +0.204 [+0.193,+0.215] 12/12 | 0/144 |
| failure-20260928/d2/b100/q1 | RoundRobin_TRQ | trq | 144 | aocc | +0.169 [+0.159,+0.179] 12/12 | +0.169 [+0.159,+0.179] 12/12 | 0/144 |
| failure-20260928/d2/b100/q1 | RoundRobin_TRQ_aware | trq | 144 | aocc | +0.334 [+0.317,+0.352] 12/12 | +0.334 [+0.317,+0.352] 12/12 | 0/144 |
| failure-20260928/d2/b100/q1 | RoundRobin_TRQ_fa | trq | 144 | aocc | +0.330 [+0.316,+0.343] 12/12 | +0.330 [+0.316,+0.343] 12/12 | 0/144 |
| failure-20260928/d2/b100/q1 | RoundRobin_TRQ_r05 | trq | 144 | aocc | +0.083 [+0.072,+0.094] 12/12 | +0.083 [+0.072,+0.094] 12/12 | 0/144 |
| failure-20260928/d2/b100/q4 | RegimeGate_oracle | core | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 141/144 (+3 at 0) |
| failure-20260928/d2/b100/q4 | RoundRobin_CMAES | core | 144 | aocc_time | -0.029 [-0.041,-0.017] 0/12 | -0.030 [-0.043,-0.017] 0/12 | 0/144 |
| failure-20260928/d2/b100/q4 | RoundRobin_Random | core | 144 | aocc_time | -0.071 [-0.084,-0.058] 0/12 | -0.072 [-0.086,-0.059] 0/12 | 0/144 |
| failure-20260928/d2/b100/q4 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc_time | +0.211 [+0.193,+0.230] 12/12 | +0.213 [+0.195,+0.232] 12/12 | 0/144 |
| failure-20260928/d2/b100/q4 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 141/144 (+3 at 0) |
| failure-20260928/d2/b100/q4 | RoundRobin_COBYQA | trq | 144 | aocc_time | -0.024 [-0.033,-0.014] 1/12 | +0.204 [+0.195,+0.214] 12/12 | 0/144 |
| failure-20260928/d2/b100/q4 | RoundRobin_TRQ | trq | 144 | aocc_time | +0.269 [+0.244,+0.293] 12/12 | +0.271 [+0.247,+0.295] 12/12 | 0/144 |
| failure-20260928/d2/b100/q4 | RoundRobin_TRQ_aware | trq | 144 | aocc_time | +0.272 [+0.253,+0.291] 12/12 | +0.274 [+0.256,+0.293] 12/12 | 0/144 |
| failure-20260928/d2/b100/q4 | RoundRobin_TRQ_fa | trq | 144 | aocc_time | +0.268 [+0.249,+0.287] 12/12 | +0.270 [+0.252,+0.288] 12/12 | 0/144 |
| failure-20260928/d2/b100/q4 | RoundRobin_TRQ_r05 | trq | 144 | aocc_time | +0.289 [+0.259,+0.319] 12/12 | +0.292 [+0.261,+0.323] 12/12 | 0/144 |
| failure-20260928/d2/b100/q16 | RegimeGate_oracle | core | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 144/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_CMAES | core | 144 | aocc_time | -0.022 [-0.033,-0.011] 0/12 | -0.019 [-0.032,-0.007] 0/12 | 0/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_Random | core | 144 | aocc_time | -0.049 [-0.063,-0.034] 0/12 | -0.051 [-0.066,-0.036] 0/12 | 0/144 |
| failure-20260928/d2/b100/q16 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc_time | +0.170 [+0.152,+0.188] 12/12 | +0.178 [+0.160,+0.195] 12/12 | 0/144 |
| failure-20260928/d2/b100/q16 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 144/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_COBYQA | trq | 144 | aocc_time | -0.099 [-0.110,-0.088] 0/12 | +0.225 [+0.214,+0.236] 12/12 | 0/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_TRQ | trq | 144 | aocc_time | +0.164 [+0.134,+0.193] 12/12 | +0.170 [+0.138,+0.201] 12/12 | 0/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_TRQ_aware | trq | 144 | aocc_time | +0.165 [+0.136,+0.194] 12/12 | +0.172 [+0.141,+0.202] 12/12 | 0/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_TRQ_fa | trq | 144 | aocc_time | +0.170 [+0.147,+0.193] 12/12 | +0.178 [+0.154,+0.202] 12/12 | 0/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_TRQ_r05 | trq | 144 | aocc_time | +0.185 [+0.168,+0.202] 12/12 | +0.192 [+0.174,+0.210] 12/12 | 0/144 |
| failure-20260928/d2/b100/q64 | RegimeGate_oracle | core | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 128/144 (+16 at 0) |
| failure-20260928/d2/b100/q64 | RoundRobin_CMAES | core | 144 | aocc_time | -0.027 [-0.035,-0.019] 0/12 | +0.000 [-0.011,+0.011] 4/12 | 0/144 (+13 at 0) |
| failure-20260928/d2/b100/q64 | RoundRobin_Random | core | 144 | aocc_time | -0.030 [-0.037,-0.024] 0/12 | -0.035 [-0.041,-0.028] 0/12 | 0/144 (+15 at 0) |
| failure-20260928/d2/b100/q64 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc_time | +0.033 [+0.023,+0.042] 12/12 | +0.068 [+0.052,+0.083] 12/12 | 0/144 |
| failure-20260928/d2/b100/q64 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 128/144 (+16 at 0) |
| failure-20260928/d2/b100/q64 | RoundRobin_COBYQA | trq | 144 | aocc_time | -0.077 [-0.083,-0.072] 0/12 | +0.251 [+0.245,+0.257] 12/12 | 0/144 (+16 at 0) |
| failure-20260928/d2/b100/q64 | RoundRobin_TRQ | trq | 144 | aocc_time | +0.074 [+0.057,+0.091] 12/12 | +0.084 [+0.064,+0.104] 12/12 | 0/144 |
| failure-20260928/d2/b100/q64 | RoundRobin_TRQ_aware | trq | 144 | aocc_time | +0.074 [+0.057,+0.091] 12/12 | +0.084 [+0.064,+0.104] 12/12 | 0/144 |
| failure-20260928/d2/b100/q64 | RoundRobin_TRQ_fa | trq | 144 | aocc_time | +0.071 [+0.053,+0.089] 12/12 | +0.079 [+0.058,+0.101] 12/12 | 0/144 |
| failure-20260928/d2/b100/q64 | RoundRobin_TRQ_r05 | trq | 144 | aocc_time | +0.110 [+0.099,+0.122] 12/12 | +0.127 [+0.115,+0.139] 12/12 | 0/144 |
| failure-20260928/d5/b100/q1 | RegimeGate_oracle | core | 144 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 118/144 (+26 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_CMAES | core | 144 | aocc | -0.009 [-0.015,-0.003] 2/12 | -0.009 [-0.015,-0.003] 2/12 | 0/144 (+12 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_Random | core | 144 | aocc | -0.052 [-0.059,-0.046] 0/12 | -0.052 [-0.059,-0.046] 0/12 | 0/144 (+24 at 0) |
| failure-20260928/d5/b100/q1 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc | +0.216 [+0.198,+0.234] 12/12 | +0.216 [+0.198,+0.234] 12/12 | 0/144 (+3 at 0) |
| failure-20260928/d5/b100/q1 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 118/144 (+26 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_COBYQA | trq | 144 | aocc | +0.110 [+0.105,+0.115] 12/12 | +0.110 [+0.105,+0.115] 12/12 | 0/144 |
| failure-20260928/d5/b100/q1 | RoundRobin_TRQ | trq | 144 | aocc | +0.050 [+0.045,+0.055] 12/12 | +0.050 [+0.045,+0.055] 12/12 | 0/144 (+8 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_TRQ_aware | trq | 144 | aocc | +0.219 [+0.212,+0.227] 12/12 | +0.219 [+0.212,+0.227] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_TRQ_fa | trq | 144 | aocc | +0.183 [+0.175,+0.191] 12/12 | +0.183 [+0.175,+0.191] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_TRQ_r05 | trq | 144 | aocc | +0.009 [+0.004,+0.015] 11/12 | +0.009 [+0.004,+0.015] 11/12 | 0/144 (+19 at 0) |
| failure-20260928/d5/b100/q4 | RegimeGate_oracle | core | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 119/144 (+25 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_CMAES | core | 144 | aocc_time | -0.003 [-0.009,+0.004] 4/12 | -0.003 [-0.009,+0.004] 4/12 | 0/144 (+14 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_Random | core | 144 | aocc_time | -0.047 [-0.053,-0.042] 0/12 | -0.047 [-0.053,-0.042] 0/12 | 0/144 (+24 at 0) |
| failure-20260928/d5/b100/q4 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc_time | +0.185 [+0.162,+0.209] 12/12 | +0.185 [+0.162,+0.209] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q4 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 119/144 (+25 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_COBYQA | trq | 144 | aocc_time | -0.003 [-0.008,+0.002] 4/12 | +0.117 [+0.112,+0.121] 12/12 | 0/144 (+23 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_TRQ | trq | 144 | aocc_time | +0.173 [+0.137,+0.210] 12/12 | +0.174 [+0.137,+0.210] 12/12 | 0/144 (+2 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_TRQ_aware | trq | 144 | aocc_time | +0.192 [+0.160,+0.223] 12/12 | +0.192 [+0.161,+0.223] 12/12 | 0/144 (+2 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_TRQ_fa | trq | 144 | aocc_time | +0.185 [+0.155,+0.216] 12/12 | +0.185 [+0.154,+0.216] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_TRQ_r05 | trq | 144 | aocc_time | +0.212 [+0.185,+0.239] 12/12 | +0.213 [+0.186,+0.240] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q16 | RegimeGate_oracle | core | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 115/144 (+29 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_CMAES | core | 144 | aocc_time | -0.019 [-0.022,-0.015] 0/12 | -0.016 [-0.020,-0.013] 0/12 | 0/144 (+25 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_Random | core | 144 | aocc_time | -0.037 [-0.041,-0.033] 0/12 | -0.039 [-0.043,-0.035] 0/12 | 0/144 (+28 at 0) |
| failure-20260928/d5/b100/q16 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc_time | +0.123 [+0.098,+0.147] 12/12 | +0.126 [+0.101,+0.151] 12/12 | 0/144 |
| failure-20260928/d5/b100/q16 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 115/144 (+29 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_COBYQA | trq | 144 | aocc_time | -0.050 [-0.053,-0.047] 0/12 | +0.126 [+0.123,+0.130] 12/12 | 0/144 (+29 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_TRQ | trq | 144 | aocc_time | +0.176 [+0.156,+0.195] 12/12 | +0.177 [+0.158,+0.196] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_TRQ_aware | trq | 144 | aocc_time | +0.178 [+0.158,+0.198] 12/12 | +0.179 [+0.159,+0.199] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_TRQ_fa | trq | 144 | aocc_time | +0.168 [+0.145,+0.190] 12/12 | +0.169 [+0.147,+0.191] 12/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_TRQ_r05 | trq | 144 | aocc_time | +0.171 [+0.135,+0.208] 12/12 | +0.172 [+0.135,+0.209] 12/12 | 0/144 (+2 at 0) |
| failure-20260928/d5/b100/q64 | RegimeGate_oracle | core | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 106/144 (+38 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_CMAES | core | 144 | aocc_time | -0.015 [-0.017,-0.012] 0/12 | -0.018 [-0.021,-0.016] 0/12 | 0/144 (+37 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_Random | core | 144 | aocc_time | -0.017 [-0.020,-0.014] 0/12 | -0.023 [-0.026,-0.019] 0/12 | 0/144 (+38 at 0) |
| failure-20260928/d5/b100/q64 | Blocks_warm_CMAES_JSO_TRQ | trq | 144 | aocc_time | +0.053 [+0.033,+0.073] 11/12 | +0.076 [+0.052,+0.101] 11/12 | 0/144 (+7 at 0) |
| failure-20260928/d5/b100/q64 | Blocks_warm_CMAES_JSO_dimbudget | trq | 144 | aocc_time | +0.000 [+0.000,+0.000] 0/12 | +0.000 [+0.000,+0.000] 0/12 | 106/144 (+38 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_COBYQA | trq | 144 | aocc_time | -0.027 [-0.029,-0.024] 0/12 | +0.148 [+0.146,+0.151] 12/12 | 0/144 (+38 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_TRQ | trq | 144 | aocc_time | +0.099 [+0.078,+0.120] 12/12 | +0.102 [+0.080,+0.125] 12/12 | 0/144 (+5 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_TRQ_aware | trq | 144 | aocc_time | +0.099 [+0.078,+0.120] 12/12 | +0.102 [+0.080,+0.125] 12/12 | 0/144 (+5 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_TRQ_fa | trq | 144 | aocc_time | +0.093 [+0.076,+0.110] 12/12 | +0.096 [+0.078,+0.114] 12/12 | 0/144 (+5 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_TRQ_r05 | trq | 144 | aocc_time | +0.155 [+0.137,+0.173] 12/12 | +0.161 [+0.142,+0.180] 12/12 | 0/144 (+1 at 0) |

## Variants − their base spec (same RNG streams, descriptive)

Every panobbgo spec that draws another spec's RNG streams (its `seed_name`) against that spec, paired over seeds on the cell's common runs, in the format of the table above: the delta carries only the variant's option (e.g. `RoundRobin_TRQ_r05`, `RoundRobin_TRQ_fa`, `RoundRobin_TRQ_aware` − `RoundRobin_TRQ`).  Variants of `Blocks_warm_CMAES_JSO` are in the table above.  *equal*: a variant is identical where its option does not act (a `failure_aware` arm on a run without failures) — on the same FP class, `(FP)` marks pairs across two.  **Descriptive**: unadjusted, not part of the Holm family.  `RoundRobin_TRQ` is nearly seed-invariant at q = 1 (box-centre start): there the CI is the variant's own seed spread on fixed instances.

| cell | spec | base | n (pairs) | metric | Δ metric [CI95] wins | Δ AOCC [CI95] wins | equal |
|---|---|---|---|---|---|---|---|
| failure-20260928/d2/b100/q1 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc | +0.166 [+0.153,+0.178] 12/12 | +0.166 [+0.153,+0.178] 12/12 | 62/144 |
| failure-20260928/d2/b100/q1 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc | +0.161 [+0.150,+0.172] 12/12 | +0.161 [+0.150,+0.172] 12/12 | 62/144 (+1 at 0) |
| failure-20260928/d2/b100/q1 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc | -0.086 [-0.088,-0.084] 0/12 | -0.086 [-0.088,-0.084] 0/12 | 0/144 (+36 at 0) |
| failure-20260928/d2/b100/q4 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc_time | +0.003 [-0.007,+0.014] 7/12 | +0.003 [-0.008,+0.014] 7/12 | 101/144 |
| failure-20260928/d2/b100/q4 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc_time | -0.001 [-0.011,+0.009] 6/12 | -0.001 [-0.012,+0.010] 6/12 | 91/144 |
| failure-20260928/d2/b100/q4 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc_time | +0.021 [-0.012,+0.053] 6/12 | +0.021 [-0.012,+0.053] 6/12 | 0/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc_time | +0.002 [-0.003,+0.006] 7/12 | +0.002 [-0.003,+0.007] 7/12 | 112/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc_time | +0.007 [-0.008,+0.021] 7/12 | +0.008 [-0.007,+0.024] 7/12 | 98/144 |
| failure-20260928/d2/b100/q16 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc_time | +0.022 [-0.013,+0.056] 7/12 | +0.022 [-0.015,+0.059] 8/12 | 0/144 |
| failure-20260928/d2/b100/q64 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc_time | -0.000 [-0.000,+0.000] 7/12 | -0.000 [-0.000,+0.000] 7/12 | 131/144 |
| failure-20260928/d2/b100/q64 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc_time | -0.003 [-0.007,+0.001] 4/12 | -0.005 [-0.010,+0.001] 4/12 | 114/144 |
| failure-20260928/d2/b100/q64 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc_time | +0.036 [+0.014,+0.058] 10/12 | +0.043 [+0.018,+0.068] 10/12 | 0/144 |
| failure-20260928/d5/b100/q1 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc | +0.170 [+0.163,+0.176] 12/12 | +0.170 [+0.163,+0.176] 12/12 | 24/144 (+12 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc | +0.133 [+0.126,+0.140] 12/12 | +0.133 [+0.126,+0.140] 12/12 | 24/144 (+12 at 0) |
| failure-20260928/d5/b100/q1 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc | -0.040 [-0.040,-0.040] 0/12 | -0.040 [-0.040,-0.040] 0/12 | 0/144 (+84 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc_time | +0.018 [+0.003,+0.034] 10/12 | +0.018 [+0.002,+0.035] 10/12 | 62/144 (+4 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc_time | +0.012 [+0.001,+0.024] 8/12 | +0.012 [+0.000,+0.023] 8/12 | 52/144 (+5 at 0) |
| failure-20260928/d5/b100/q4 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc_time | +0.039 [+0.003,+0.076] 9/12 | +0.040 [+0.004,+0.076] 9/12 | 0/144 |
| failure-20260928/d5/b100/q16 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc_time | +0.002 [-0.002,+0.007] 6/12 | +0.002 [-0.002,+0.007] 6/12 | 81/144 (+8 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc_time | -0.008 [-0.018,+0.001] 3/12 | -0.008 [-0.018,+0.001] 3/12 | 57/144 (+8 at 0) |
| failure-20260928/d5/b100/q16 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc_time | -0.004 [-0.050,+0.042] 6/12 | -0.005 [-0.052,+0.042] 6/12 | 0/144 (+1 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_TRQ_aware | RoundRobin_TRQ | 144 | aocc_time | -0.000 [-0.001,+0.001] 6/12 | -0.000 [-0.001,+0.001] 6/12 | 101/144 (+25 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_TRQ_fa | RoundRobin_TRQ | 144 | aocc_time | -0.006 [-0.014,+0.002] 4/12 | -0.006 [-0.015,+0.002] 4/12 | 74/144 (+25 at 0) |
| failure-20260928/d5/b100/q64 | RoundRobin_TRQ_r05 | RoundRobin_TRQ | 144 | aocc_time | +0.056 [+0.026,+0.085] 10/12 | +0.059 [+0.028,+0.089] 10/12 | 0/144 (+3 at 0) |

## Per family: Blocks_warm_CMAES_JSO − pool best (headline metric)

Δ per family (paired over seeds on that family's instances); the roadmap claim is *never much worse on any class*, so read the minimum of each row.

| cell | ellipsoid_fhs_crash | rastrigin_fball_crash | rosenbrock_fhs_tmo | sharp_ridge_fbox_tmo |
|---|---|---|---|---|
| failure-20260928/d2/b100/q1 | -0.276 [-0.343,-0.210] 0/12 | +0.022 [-0.020,+0.064] 8/12 | -0.094 [-0.156,-0.033] 1/12 | +0.047 [+0.011,+0.082] 10/12 |
| failure-20260928/d2/b100/q4 | +0.046 [+0.034,+0.057] 12/12 | -0.004 [-0.042,+0.035] 3/12 | +0.043 [+0.005,+0.082] 8/12 | +0.016 [-0.009,+0.040] 8/12 |
| failure-20260928/d2/b100/q16 | +0.029 [+0.014,+0.043] 10/12 | +0.008 [-0.008,+0.024] 6/12 | +0.044 [+0.010,+0.077] 9/12 | +0.013 [-0.004,+0.029] 7/12 |
| failure-20260928/d2/b100/q64 | +0.005 [-0.007,+0.017] 8/12 | +0.006 [-0.004,+0.016] 8/12 | +0.013 [-0.012,+0.039] 8/12 | +0.016 [+0.003,+0.029] 10/12 |
| failure-20260928/d5/b100/q1 | -0.042 [-0.059,-0.024] 0/12 | +0.036 [+0.028,+0.045] 12/12 | -0.005 [-0.036,+0.025] 7/12 | -0.037 [-0.062,-0.012] 2/12 |
| failure-20260928/d5/b100/q4 | +0.006 [+0.002,+0.010] 9/12 | -0.001 [-0.007,+0.005] 6/12 | +0.032 [+0.009,+0.054] 10/12 | +0.003 [-0.013,+0.020] 9/12 |
| failure-20260928/d5/b100/q16 | +0.001 [+0.000,+0.002] 7/12 | -0.003 [-0.009,+0.003] 3/12 | +0.023 [+0.013,+0.034] 11/12 | +0.043 [+0.034,+0.052] 12/12 |
| failure-20260928/d5/b100/q64 | +0.000 [-0.000,+0.000] 1/12 | -0.001 [-0.010,+0.007] 5/12 | +0.018 [+0.010,+0.025] 12/12 | +0.018 [+0.011,+0.026] 11/12 |

### failure-20260928/d2/b100/q1 (headline: aocc)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time PyBOBYQA (sequential).  Planned 20 strategies, present 20.

| strategy | seeds | AOCC | aocc_time | Δ aocc vs PyBOBYQA (sequential) (pool best) | Δ aocc vs TuRBO1 | Δ aocc vs BoTorch_qLogEI | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_aware | 12/12 | 0.505 | 0.504 | +0.259 [+0.235,+0.283] 12/12 | +0.313 [+0.296,+0.330] 12/12 | +0.355 [+0.344,+0.367] 12/12 | 0 | 0.6 |
| RoundRobin_TRQ_fa | 12/12 | 0.500 | 0.499 | +0.254 [+0.233,+0.275] 12/12 | +0.308 [+0.292,+0.325] 12/12 | +0.350 [+0.339,+0.361] 12/12 | 0 | 1.1 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.409 | 0.409 | +0.164 [+0.138,+0.189] 12/12 | +0.218 [+0.199,+0.237] 12/12 | +0.260 [+0.245,+0.275] 12/12 | 0 | 0.3 |
| RoundRobin_COBYQA | 12/12 | 0.374 | 0.373 | +0.129 [+0.108,+0.149] 12/12 | +0.183 [+0.174,+0.192] 12/12 | +0.225 [+0.217,+0.233] 12/12 | 0 | 2.1 |
| RoundRobin_TRQ | 12/12 | 0.339 | 0.338 | +0.093 [+0.073,+0.114] 12/12 | +0.148 [+0.138,+0.157] 12/12 | +0.189 [+0.181,+0.198] 12/12 | 0 | 0.4 |
| RoundRobin_TRQ_r05 | 12/12 | 0.253 | 0.252 | +0.007 [-0.013,+0.028] 6/12 | +0.062 [+0.052,+0.071] 12/12 | +0.103 [+0.096,+0.111] 12/12 | 0 | 0.2 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.246 | 0.245 | – | – | – | 0 | 0.4 |
| TuRBO1 (pool) | 12/12 | 0.191 | 0.191 | – | – | – | 0 | 111.2 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.170 | 0.170 | -0.075 [-0.096,-0.055] 0/12 | -0.021 [-0.036,-0.006] 3/12 | +0.021 [+0.006,+0.035] 11/12 | 0 | 0.3 |
| RegimeGate_oracle | 12/12 | 0.170 | 0.170 | -0.075 [-0.096,-0.055] 0/12 | -0.021 [-0.036,-0.006] 3/12 | +0.021 [+0.006,+0.035] 11/12 | 0 | 0.3 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.170 | 0.170 | -0.075 [-0.096,-0.055] 0/12 | -0.021 [-0.036,-0.006] 3/12 | +0.021 [+0.006,+0.035] 11/12 | 0 | 0.2 |
| BoTorch_qLogEI (pool) | 12/12 | 0.149 | 0.149 | – | – | – | 0 | 224.4 |
| RoundRobin_CMAES | 12/12 | 0.148 | 0.148 | -0.097 [-0.117,-0.078] 0/12 | -0.043 [-0.058,-0.028] 0/12 | -0.001 [-0.012,+0.010] 5/12 | 0 | 0.1 |
| Optuna_TPE (pool) | 12/12 | 0.146 | 0.145 | – | – | – | 0 | 0.7 |
| NGOpt (pool) | 12/12 | 0.137 | 0.137 | – | – | – | 0 | 2.6 |
| Optuna_CmaEs (pool) | 12/12 | 0.136 | 0.136 | – | – | – | 0 | 0.3 |
| pycma_IPOP (pool) | 12/12 | 0.129 | 0.128 | – | – | – | 0 | 0.2 |
| pycma_BIPOP (pool) | 12/12 | 0.128 | 0.127 | – | – | – | 0 | 0.1 |
| SMAC_BB (q=1 only) (reference) | 10/12! | 0.123 | 0.123 | – | – | – | 0 | 348.9 |
| RoundRobin_Random | 12/12 | 0.099 | 0.099 | -0.147 [-0.170,-0.124] 0/12 | -0.092 [-0.105,-0.080] 0/12 | -0.051 [-0.059,-0.042] 0/12 | 0 | 0.1 |

### failure-20260928/d2/b100/q4 (headline: aocc_time)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time BoTorch_qLogEI.  Planned 19 strategies, present 19.

| strategy | seeds | AOCC | aocc_time | Δ aocc_time vs BoTorch_qLogEI (pool best) | Δ aocc_time vs Optuna_TPE | Δ aocc_time vs NGOpt | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.461 | 0.457 | +0.315 [+0.286,+0.343] 12/12 | +0.317 [+0.287,+0.347] 12/12 | +0.328 [+0.293,+0.364] 12/12 | 0 | 0.5 |
| RoundRobin_TRQ_aware | 12/12 | 0.444 | 0.440 | +0.297 [+0.274,+0.321] 12/12 | +0.300 [+0.279,+0.321] 12/12 | +0.311 [+0.284,+0.338] 12/12 | 0 | 0.7 |
| RoundRobin_TRQ | 12/12 | 0.441 | 0.436 | +0.294 [+0.266,+0.322] 12/12 | +0.297 [+0.270,+0.323] 12/12 | +0.307 [+0.277,+0.338] 12/12 | 0 | 0.7 |
| RoundRobin_TRQ_fa | 12/12 | 0.440 | 0.435 | +0.293 [+0.269,+0.317] 12/12 | +0.296 [+0.274,+0.317] 12/12 | +0.307 [+0.279,+0.334] 12/12 | 0 | 1.0 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.383 | 0.379 | +0.236 [+0.215,+0.258] 12/12 | +0.239 [+0.218,+0.260] 12/12 | +0.250 [+0.225,+0.275] 12/12 | 0 | 0.4 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.170 | 0.168 | +0.025 [+0.014,+0.036] 12/12 | +0.028 [+0.016,+0.040] 11/12 | +0.039 [+0.024,+0.054] 11/12 | 0 | 0.2 |
| RegimeGate_oracle | 12/12 | 0.170 | 0.168 | +0.025 [+0.014,+0.036] 12/12 | +0.028 [+0.016,+0.040] 11/12 | +0.039 [+0.024,+0.054] 11/12 | 0 | 0.2 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.170 | 0.168 | +0.025 [+0.014,+0.036] 12/12 | +0.028 [+0.016,+0.040] 11/12 | +0.039 [+0.024,+0.054] 11/12 | 0 | 0.2 |
| RoundRobin_COBYQA | 12/12 | 0.374 | 0.144 | +0.001 [-0.005,+0.008] 7/12 | +0.004 [-0.003,+0.011] 8/12 | +0.015 [-0.001,+0.031] 8/12 | 0 | 2.2 |
| BoTorch_qLogEI (pool) | 12/12 | 0.144 | 0.142 | – | – | – | 0 | 243.7 |
| Optuna_TPE (pool) | 12/12 | 0.141 | 0.140 | – | – | – | 0 | 0.7 |
| RoundRobin_CMAES | 12/12 | 0.140 | 0.139 | -0.004 [-0.013,+0.005] 5/12 | -0.001 [-0.011,+0.008] 6/12 | +0.010 [-0.009,+0.028] 8/12 | 0 | 0.1 |
| NGOpt (pool) | 12/12 | 0.130 | 0.129 | – | – | – | 0 | 2.6 |
| Optuna_CmaEs (pool) | 12/12 | 0.119 | 0.117 | – | – | – | 0 | 0.3 |
| TuRBO1 (pool) | 12/12 | 0.141 | 0.115 | – | – | – | 0 | 22.8 |
| pycma_IPOP (pool) | 12/12 | 0.129 | 0.107 | – | – | – | 0 | 0.1 |
| pycma_BIPOP (pool) | 12/12 | 0.128 | 0.104 | – | – | – | 0 | 0.1 |
| RoundRobin_Random | 12/12 | 0.098 | 0.097 | -0.046 [-0.055,-0.036] 0/12 | -0.043 [-0.055,-0.031] 0/12 | -0.032 [-0.047,-0.017] 0/12 | 0 | 0.1 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.246 | 0.086 | – | – | – | 0 | 0.5 |

### failure-20260928/d2/b100/q16 (headline: aocc_time)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time BoTorch_qLogEI.  Planned 19 strategies, present 19.

| strategy | seeds | AOCC | aocc_time | Δ aocc_time vs BoTorch_qLogEI (pool best) | Δ aocc_time vs Optuna_TPE | Δ aocc_time vs Optuna_CmaEs | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.341 | 0.328 | +0.208 [+0.189,+0.228] 12/12 | +0.208 [+0.184,+0.233] 12/12 | +0.230 [+0.207,+0.252] 12/12 | 0 | 0.9 |
| RoundRobin_TRQ_fa | 12/12 | 0.328 | 0.313 | +0.193 [+0.168,+0.219] 12/12 | +0.193 [+0.165,+0.221] 12/12 | +0.215 [+0.190,+0.240] 12/12 | 0 | 1.4 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.327 | 0.313 | +0.193 [+0.175,+0.211] 12/12 | +0.193 [+0.176,+0.211] 12/12 | +0.215 [+0.200,+0.229] 12/12 | 0 | 0.4 |
| RoundRobin_TRQ_aware | 12/12 | 0.321 | 0.308 | +0.188 [+0.156,+0.221] 12/12 | +0.188 [+0.155,+0.221] 12/12 | +0.210 [+0.178,+0.241] 12/12 | 0 | 1.0 |
| RoundRobin_TRQ | 12/12 | 0.319 | 0.306 | +0.187 [+0.153,+0.220] 12/12 | +0.187 [+0.153,+0.221] 12/12 | +0.208 [+0.175,+0.241] 12/12 | 0 | 1.0 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.150 | 0.143 | +0.023 [+0.013,+0.034] 12/12 | +0.023 [+0.010,+0.037] 11/12 | +0.045 [+0.032,+0.057] 12/12 | 0 | 0.2 |
| RegimeGate_oracle | 12/12 | 0.150 | 0.143 | +0.023 [+0.013,+0.034] 12/12 | +0.023 [+0.010,+0.037] 11/12 | +0.045 [+0.032,+0.057] 12/12 | 0 | 0.2 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.150 | 0.143 | +0.023 [+0.013,+0.034] 12/12 | +0.023 [+0.010,+0.037] 11/12 | +0.045 [+0.032,+0.057] 12/12 | 0 | 0.2 |
| RoundRobin_CMAES | 12/12 | 0.130 | 0.121 | +0.001 [-0.006,+0.009] 6/12 | +0.001 [-0.006,+0.008] 6/12 | +0.022 [+0.014,+0.031] 11/12 | 0 | 0.1 |
| BoTorch_qLogEI (pool) | 12/12 | 0.125 | 0.120 | – | – | – | 0 | 297.4 |
| Optuna_TPE (pool) | 12/12 | 0.125 | 0.120 | – | – | – | 0 | 0.7 |
| Optuna_CmaEs (pool) | 12/12 | 0.103 | 0.098 | – | – | – | 0 | 0.3 |
| RoundRobin_Random | 12/12 | 0.099 | 0.094 | -0.025 [-0.033,-0.017] 1/12 | -0.025 [-0.036,-0.015] 1/12 | -0.004 [-0.013,+0.005] 5/12 | 0 | 0.1 |
| TuRBO1 (pool) | 12/12 | 0.132 | 0.089 | – | – | – | 0 | 10.2 |
| NGOpt (pool) | 12/12 | 0.085 | 0.081 | – | – | – | 0 | 2.0 |
| pycma_IPOP (pool) | 12/12 | 0.107 | 0.073 | – | – | – | 0 | 0.1 |
| pycma_BIPOP (pool) | 12/12 | 0.105 | 0.071 | – | – | – | 0 | 0.1 |
| RoundRobin_COBYQA | 12/12 | 0.374 | 0.044 | -0.076 [-0.080,-0.071] 0/12 | -0.076 [-0.082,-0.069] 0/12 | -0.054 [-0.061,-0.048] 0/12 | 0 | 2.3 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.246 | 0.029 | – | – | – | 0 | 0.4 |

### failure-20260928/d2/b100/q64 (headline: aocc_time)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time Optuna_TPE.  Planned 19 strategies, present 19.

| strategy | seeds | AOCC | aocc_time | Δ aocc_time vs Optuna_TPE (pool best) | Δ aocc_time vs BoTorch_qLogEI | Δ aocc_time vs Optuna_CmaEs | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.250 | 0.207 | +0.120 [+0.111,+0.129] 12/12 | +0.122 [+0.111,+0.133] 12/12 | +0.130 [+0.118,+0.141] 12/12 | 0 | 1.4 |
| RoundRobin_TRQ | 12/12 | 0.207 | 0.171 | +0.084 [+0.066,+0.102] 12/12 | +0.086 [+0.072,+0.099] 12/12 | +0.093 [+0.076,+0.111] 12/12 | 0 | 1.5 |
| RoundRobin_TRQ_aware | 12/12 | 0.207 | 0.171 | +0.084 [+0.066,+0.102] 12/12 | +0.086 [+0.072,+0.099] 12/12 | +0.093 [+0.076,+0.111] 12/12 | 0 | 1.5 |
| RoundRobin_TRQ_fa | 12/12 | 0.203 | 0.168 | +0.081 [+0.062,+0.100] 12/12 | +0.083 [+0.067,+0.098] 12/12 | +0.090 [+0.072,+0.109] 12/12 | 0 | 1.7 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.191 | 0.129 | +0.043 [+0.030,+0.055] 12/12 | +0.044 [+0.031,+0.058] 12/12 | +0.052 [+0.040,+0.064] 12/12 | 0 | 0.3 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.123 | 0.097 | +0.010 [+0.003,+0.017] 10/12 | +0.012 [+0.003,+0.020] 11/12 | +0.019 [+0.014,+0.024] 12/12 | 0 | 0.2 |
| RegimeGate_oracle | 12/12 | 0.123 | 0.097 | +0.010 [+0.003,+0.017] 10/12 | +0.012 [+0.003,+0.020] 11/12 | +0.019 [+0.014,+0.024] 12/12 | 0 | 0.2 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.123 | 0.097 | +0.010 [+0.003,+0.017] 10/12 | +0.012 [+0.003,+0.020] 11/12 | +0.019 [+0.014,+0.024] 12/12 | 0 | 0.1 |
| Optuna_TPE (pool) | 12/12 | 0.104 | 0.087 | – | – | – | 0 | 0.6 |
| BoTorch_qLogEI (pool) | 12/12 | 0.101 | 0.085 | – | – | – | 0 | 701.7 |
| Optuna_CmaEs (pool) | 12/12 | 0.090 | 0.077 | – | – | – | 0 | 0.3 |
| TuRBO1 (pool) | 12/12 | 0.113 | 0.072 | – | – | – | 0 | 2.4 |
| RoundRobin_CMAES | 12/12 | 0.123 | 0.070 | -0.017 [-0.024,-0.010] 0/12 | -0.015 [-0.020,-0.010] 0/12 | -0.008 [-0.015,-0.000] 3/12 | 0 | 0.1 |
| RoundRobin_Random | 12/12 | 0.089 | 0.066 | -0.020 [-0.027,-0.014] 0/12 | -0.019 [-0.024,-0.013] 0/12 | -0.011 [-0.017,-0.005] 1/12 | 0 | 0.1 |
| pycma_IPOP (pool) | 12/12 | 0.087 | 0.059 | – | – | – | 0 | 0.1 |
| pycma_BIPOP (pool) | 12/12 | 0.083 | 0.056 | – | – | – | 0 | 0.1 |
| NGOpt (pool) | 12/12 | 0.045 | 0.037 | – | – | – | 0 | 0.7 |
| RoundRobin_COBYQA | 12/12 | 0.374 | 0.019 | -0.067 [-0.072,-0.062] 0/12 | -0.066 [-0.071,-0.060] 0/12 | -0.058 [-0.063,-0.052] 0/12 | 0 | 2.4 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.246 | 0.008 | – | – | – | 0 | 0.4 |

### failure-20260928/d5/b100/q1 (headline: aocc)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time PyBOBYQA (sequential).  Planned 19 strategies, present 19.

| strategy | seeds | AOCC | aocc_time | Δ aocc vs PyBOBYQA (sequential) (pool best) | Δ aocc vs TuRBO1 | Δ aocc vs Optuna_CmaEs | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_aware | 12/12 | 0.293 | 0.293 | +0.208 [+0.197,+0.218] 12/12 | +0.220 [+0.214,+0.226] 12/12 | +0.227 [+0.220,+0.235] 12/12 | 0 | 2.6 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.290 | 0.290 | +0.204 [+0.181,+0.227] 12/12 | +0.217 [+0.197,+0.236] 12/12 | +0.224 [+0.207,+0.241] 12/12 | 0 | 0.9 |
| RoundRobin_TRQ_fa | 12/12 | 0.257 | 0.256 | +0.171 [+0.161,+0.180] 12/12 | +0.183 [+0.177,+0.190] 12/12 | +0.191 [+0.183,+0.199] 12/12 | 0 | 5.1 |
| RoundRobin_COBYQA | 12/12 | 0.184 | 0.184 | +0.098 [+0.087,+0.108] 12/12 | +0.110 [+0.105,+0.115] 12/12 | +0.118 [+0.115,+0.121] 12/12 | 0 | 3.0 |
| RoundRobin_TRQ | 12/12 | 0.124 | 0.123 | +0.038 [+0.027,+0.048] 12/12 | +0.050 [+0.045,+0.055] 12/12 | +0.058 [+0.055,+0.061] 12/12 | 0 | 0.7 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.086 | 0.085 | – | – | – | 0 | 1.9 |
| RoundRobin_TRQ_r05 | 12/12 | 0.083 | 0.083 | -0.002 [-0.013,+0.008] 4/12 | +0.010 [+0.005,+0.015] 11/12 | +0.017 [+0.014,+0.021] 12/12 | 0 | 0.7 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.074 | 0.074 | -0.012 [-0.023,-0.001] 4/12 | +0.001 [-0.006,+0.008] 6/12 | +0.008 [+0.001,+0.015] 10/12 | 0 | 0.4 |
| RegimeGate_oracle | 12/12 | 0.074 | 0.074 | -0.012 [-0.023,-0.001] 4/12 | +0.001 [-0.006,+0.008] 6/12 | +0.008 [+0.001,+0.015] 10/12 | 0 | 0.4 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.074 | 0.074 | -0.012 [-0.023,-0.001] 4/12 | +0.001 [-0.006,+0.008] 6/12 | +0.008 [+0.001,+0.015] 10/12 | 0 | 0.5 |
| TuRBO1 (pool) | 12/12 | 0.073 | 0.073 | – | – | – | 0 | 231.2 |
| Optuna_CmaEs (pool) | 12/12 | 0.066 | 0.066 | – | – | – | 0 | 0.7 |
| RoundRobin_CMAES | 12/12 | 0.065 | 0.065 | -0.021 [-0.033,-0.009] 2/12 | -0.009 [-0.012,-0.005] 0/12 | -0.001 [-0.007,+0.005] 7/12 | 0 | 0.2 |
| NGOpt (pool) | 12/12 | 0.063 | 0.064 | – | – | – | 0 | 7.9 |
| Optuna_TPE (pool) | 12/12 | 0.056 | 0.056 | – | – | – | 0 | 3.1 |
| pycma_BIPOP (pool) | 12/12 | 0.051 | 0.051 | – | – | – | 0 | 0.2 |
| pycma_IPOP (pool) | 12/12 | 0.050 | 0.050 | – | – | – | 0 | 0.2 |
| BoTorch_qLogEI (pool) | 12/12 | 0.037 | 0.037 | – | – | – | 0 | 1755.0 |
| RoundRobin_Random | 12/12 | 0.021 | 0.022 | -0.064 [-0.076,-0.053] 0/12 | -0.052 [-0.059,-0.045] 0/12 | -0.044 [-0.050,-0.039] 0/12 | 0 | 0.2 |

### failure-20260928/d5/b100/q4 (headline: aocc_time)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time TuRBO1.  Planned 19 strategies, present 19.

| strategy | seeds | AOCC | aocc_time | Δ aocc_time vs TuRBO1 (pool best) | Δ aocc_time vs Optuna_TPE | Δ aocc_time vs Optuna_CmaEs | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.280 | 0.279 | +0.222 [+0.192,+0.252] 12/12 | +0.226 [+0.197,+0.255] 12/12 | +0.233 [+0.204,+0.262] 12/12 | 0 | 1.8 |
| RoundRobin_TRQ_aware | 12/12 | 0.259 | 0.259 | +0.202 [+0.172,+0.232] 12/12 | +0.205 [+0.175,+0.235] 12/12 | +0.212 [+0.183,+0.241] 12/12 | 0 | 2.2 |
| RoundRobin_TRQ_fa | 12/12 | 0.252 | 0.252 | +0.196 [+0.166,+0.225] 12/12 | +0.199 [+0.169,+0.229] 12/12 | +0.206 [+0.177,+0.234] 12/12 | 0 | 4.4 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.252 | 0.252 | +0.195 [+0.174,+0.216] 12/12 | +0.199 [+0.175,+0.222] 12/12 | +0.205 [+0.183,+0.228] 12/12 | 0 | 0.9 |
| RoundRobin_TRQ | 12/12 | 0.241 | 0.240 | +0.183 [+0.149,+0.218] 12/12 | +0.187 [+0.152,+0.222] 12/12 | +0.194 [+0.160,+0.227] 12/12 | 0 | 1.8 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.067 | 0.067 | +0.010 [+0.003,+0.017] 11/12 | +0.014 [+0.008,+0.019] 11/12 | +0.020 [+0.015,+0.026] 12/12 | 0 | 0.3 |
| RegimeGate_oracle | 12/12 | 0.067 | 0.067 | +0.010 [+0.003,+0.017] 11/12 | +0.014 [+0.008,+0.019] 11/12 | +0.020 [+0.015,+0.026] 12/12 | 0 | 0.3 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.067 | 0.067 | +0.010 [+0.003,+0.017] 11/12 | +0.014 [+0.008,+0.019] 11/12 | +0.020 [+0.015,+0.026] 12/12 | 0 | 0.5 |
| RoundRobin_CMAES | 12/12 | 0.064 | 0.064 | +0.007 [+0.003,+0.012] 10/12 | +0.011 [+0.007,+0.015] 11/12 | +0.018 [+0.013,+0.022] 12/12 | 0 | 0.1 |
| RoundRobin_COBYQA | 12/12 | 0.184 | 0.064 | +0.007 [+0.004,+0.010] 12/12 | +0.011 [+0.008,+0.013] 12/12 | +0.017 [+0.014,+0.020] 12/12 | 0 | 2.8 |
| TuRBO1 (pool) | 12/12 | 0.068 | 0.057 | – | – | – | 0 | 58.9 |
| Optuna_TPE (pool) | 12/12 | 0.053 | 0.053 | – | – | – | 0 | 2.1 |
| Optuna_CmaEs (pool) | 12/12 | 0.047 | 0.047 | – | – | – | 0 | 0.5 |
| pycma_BIPOP (pool) | 12/12 | 0.051 | 0.037 | – | – | – | 0 | 0.1 |
| pycma_IPOP (pool) | 12/12 | 0.050 | 0.037 | – | – | – | 0 | 0.1 |
| BoTorch_qLogEI (pool) | 12/12 | 0.031 | 0.031 | – | – | – | 0 | 1958.6 |
| NGOpt (pool) | 12/12 | 0.030 | 0.030 | – | – | – | 0 | 4.5 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.086 | 0.023 | – | – | – | 0 | 1.1 |
| RoundRobin_Random | 12/12 | 0.020 | 0.020 | -0.037 [-0.040,-0.034] 0/12 | -0.034 [-0.037,-0.031] 0/12 | -0.027 [-0.031,-0.023] 0/12 | 0 | 0.1 |

### failure-20260928/d5/b100/q16 (headline: aocc_time)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time Optuna_TPE.  Planned 19 strategies, present 19.

| strategy | seeds | AOCC | aocc_time | Δ aocc_time vs Optuna_TPE (pool best) | Δ aocc_time vs TuRBO1 | Δ aocc_time vs BoTorch_qLogEI | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_aware | 12/12 | 0.237 | 0.233 | +0.194 [+0.173,+0.214] 12/12 | +0.205 [+0.185,+0.225] 12/12 | +0.207 [+0.188,+0.226] 12/12 | 0 | 2.4 |
| RoundRobin_TRQ | 12/12 | 0.235 | 0.231 | +0.192 [+0.172,+0.211] 12/12 | +0.203 [+0.184,+0.221] 12/12 | +0.204 [+0.186,+0.222] 12/12 | 0 | 2.4 |
| RoundRobin_TRQ_r05 | 12/12 | 0.229 | 0.227 | +0.187 [+0.151,+0.224] 12/12 | +0.199 [+0.162,+0.235] 12/12 | +0.200 [+0.163,+0.238] 12/12 | 0 | 2.2 |
| RoundRobin_TRQ_fa | 12/12 | 0.226 | 0.223 | +0.184 [+0.160,+0.207] 12/12 | +0.195 [+0.173,+0.216] 12/12 | +0.196 [+0.175,+0.218] 12/12 | 0 | 4.4 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.184 | 0.178 | +0.138 [+0.114,+0.163] 12/12 | +0.150 [+0.124,+0.176] 12/12 | +0.151 [+0.126,+0.177] 12/12 | 0 | 1.0 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.058 | 0.055 | +0.016 [+0.013,+0.019] 12/12 | +0.027 [+0.023,+0.032] 12/12 | +0.029 [+0.026,+0.032] 12/12 | 0 | 0.5 |
| RegimeGate_oracle | 12/12 | 0.058 | 0.055 | +0.016 [+0.013,+0.019] 12/12 | +0.027 [+0.023,+0.032] 12/12 | +0.029 [+0.026,+0.032] 12/12 | 0 | 0.5 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.058 | 0.055 | +0.016 [+0.013,+0.019] 12/12 | +0.027 [+0.023,+0.032] 12/12 | +0.029 [+0.026,+0.032] 12/12 | 0 | 0.4 |
| Optuna_TPE (pool) | 12/12 | 0.040 | 0.039 | – | – | – | 0 | 3.8 |
| RoundRobin_CMAES | 12/12 | 0.041 | 0.037 | -0.003 [-0.006,+0.001] 3/12 | +0.009 [+0.005,+0.012] 11/12 | +0.010 [+0.008,+0.013] 12/12 | 0 | 0.3 |
| TuRBO1 (pool) | 12/12 | 0.054 | 0.028 | – | – | – | 0 | 24.5 |
| BoTorch_qLogEI (pool) | 12/12 | 0.027 | 0.026 | – | – | – | 0 | 2222.7 |
| Optuna_CmaEs (pool) | 12/12 | 0.023 | 0.023 | – | – | – | 0 | 1.0 |
| RoundRobin_Random | 12/12 | 0.019 | 0.018 | -0.021 [-0.025,-0.017] 0/12 | -0.010 [-0.014,-0.006] 0/12 | -0.008 [-0.010,-0.006] 0/12 | 0 | 0.3 |
| NGOpt (pool) | 12/12 | 0.015 | 0.015 | – | – | – | 0 | 8.8 |
| pycma_BIPOP (pool) | 12/12 | 0.030 | 0.012 | – | – | – | 0 | 0.2 |
| pycma_IPOP (pool) | 12/12 | 0.029 | 0.012 | – | – | – | 0 | 0.2 |
| RoundRobin_COBYQA | 12/12 | 0.184 | 0.005 | -0.034 [-0.037,-0.032] 0/12 | -0.023 [-0.027,-0.019] 0/12 | -0.021 [-0.023,-0.020] 0/12 | 0 | 2.7 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.086 | 0.004 | – | – | – | 0 | 2.5 |

### failure-20260928/d5/b100/q64 (headline: aocc_time)

Pool: BoTorch_qLogEI, NGOpt, Optuna_CmaEs, Optuna_TPE, PyBOBYQA (sequential), TuRBO1, pycma_BIPOP, pycma_IPOP.  Pool best: AOCC PyBOBYQA (sequential), aocc_time Optuna_TPE.  Planned 19 strategies, present 19.

| strategy | seeds | AOCC | aocc_time | Δ aocc_time vs Optuna_TPE (pool best) | Δ aocc_time vs BoTorch_qLogEI | Δ aocc_time vs Optuna_CmaEs | errors | s/run |
|---|---|---|---|---|---|---|---|---|
| RoundRobin_TRQ_r05 | 12/12 | 0.196 | 0.183 | +0.163 [+0.145,+0.181] 12/12 | +0.165 [+0.146,+0.184] 12/12 | +0.171 [+0.153,+0.189] 12/12 | 0 | 2.5 |
| RoundRobin_TRQ | 12/12 | 0.138 | 0.127 | +0.108 [+0.086,+0.129] 12/12 | +0.109 [+0.089,+0.130] 12/12 | +0.115 [+0.094,+0.137] 12/12 | 0 | 2.8 |
| RoundRobin_TRQ_aware | 12/12 | 0.138 | 0.127 | +0.108 [+0.086,+0.129] 12/12 | +0.109 [+0.089,+0.130] 12/12 | +0.115 [+0.094,+0.137] 12/12 | 0 | 3.0 |
| RoundRobin_TRQ_fa | 12/12 | 0.131 | 0.121 | +0.102 [+0.084,+0.119] 12/12 | +0.103 [+0.087,+0.120] 12/12 | +0.109 [+0.092,+0.127] 12/12 | 0 | 4.7 |
| Blocks_warm_CMAES_JSO_TRQ | 12/12 | 0.112 | 0.081 | +0.062 [+0.041,+0.082] 12/12 | +0.063 [+0.041,+0.086] 12/12 | +0.069 [+0.048,+0.091] 12/12 | 0 | 0.8 |
| **Blocks_warm_CMAES_JSO** | 12/12 | 0.035 | 0.028 | +0.009 [+0.006,+0.012] 11/12 | +0.010 [+0.008,+0.013] 12/12 | +0.016 [+0.013,+0.019] 12/12 | 0 | 0.4 |
| RegimeGate_oracle | 12/12 | 0.035 | 0.028 | +0.009 [+0.006,+0.012] 11/12 | +0.010 [+0.008,+0.013] 12/12 | +0.016 [+0.013,+0.019] 12/12 | 0 | 0.4 |
| Blocks_warm_CMAES_JSO_dimbudget | 12/12 | 0.035 | 0.028 | +0.009 [+0.006,+0.012] 11/12 | +0.010 [+0.008,+0.013] 12/12 | +0.016 [+0.013,+0.019] 12/12 | 0 | 0.4 |
| Optuna_TPE (pool) | 12/12 | 0.021 | 0.020 | – | – | – | 0 | 3.6 |
| BoTorch_qLogEI (pool) | 12/12 | 0.019 | 0.018 | – | – | – | 0 | 4370.0 |
| RoundRobin_CMAES | 12/12 | 0.017 | 0.014 | -0.006 [-0.008,-0.004] 0/12 | -0.004 [-0.006,-0.002] 1/12 | +0.002 [-0.001,+0.004] 7/12 | 0 | 0.2 |
| Optuna_CmaEs (pool) | 12/12 | 0.013 | 0.012 | – | – | – | 0 | 1.1 |
| RoundRobin_Random | 12/12 | 0.013 | 0.011 | -0.008 [-0.011,-0.006] 0/12 | -0.007 [-0.008,-0.006] 0/12 | -0.001 [-0.003,+0.001] 7/12 | 0 | 0.2 |
| TuRBO1 (pool) | 12/12 | 0.024 | 0.011 | – | – | – | 0 | 9.4 |
| pycma_IPOP (pool) | 12/12 | 0.013 | 0.007 | – | – | – | 0 | 0.1 |
| pycma_BIPOP (pool) | 12/12 | 0.013 | 0.007 | – | – | – | 0 | 0.1 |
| NGOpt (pool) | 12/12 | 0.004 | 0.004 | – | – | – | 0 | 2.4 |
| RoundRobin_COBYQA | 12/12 | 0.184 | 0.001 | -0.018 [-0.020,-0.016] 0/12 | -0.016 [-0.017,-0.015] 0/12 | -0.010 [-0.012,-0.009] 0/12 | 0 | 2.9 |
| PyBOBYQA (sequential) (pool) | 12/12 | 0.086 | 0.001 | – | – | – | 0 | 2.1 |

## Missing / failed units, unreadable files

- missing: SMAC.failure-20260928.b100.q1.d2.s4008
- missing: SMAC.failure-20260928.b100.q1.d2.s4009
