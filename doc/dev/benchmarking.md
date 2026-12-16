# Benchmarking and evidence

How to measure a change and what a PR has to show.  The user-facing guide
with the full background is
[`doc/source/guide_benchmarking.rst`](../source/guide_benchmarking.rst).

## Two metrics

*   **AOCC** on the IOH / MA-BBOB and family batteries is the **metric of
    record** (`planning/GOAL.md`).
*   **`composite_score`** ∈ [0, 1] on the internal battery
    (`benchmark_harness.py`) is a frozen legacy contract: keep it from
    regressing, do not optimize for it.  Its formula (`panobbgo/harness.py`)
    and the default randomized battery change only with an architectural
    decision record — extend through opt-in flags.
*   The two do not interconvert; a change can improve one and regress the
    other.  Measure whenever you change a strategy, a heuristic, core
    evaluation or constraint handling, or a benchmark registry.

## Evaluations, not wall time

Progress is counted in **objective evaluations**.  Every measurement runs
with `sync_eval`, seeded, so a run is bit-reproducible on one machine and
independent of its speed and load, which is why time-based termination or
stall guards are never a quality signal.  It is **not** independent of the
floating-point environment: GitHub runners come in at least two FP classes,
even within one workflow run (AVX2 hosts, and AVX-512 hosts where OpenBLAS
picks its SkylakeX/Zen4 kernels and numpy its `X86_V4` loops), and
last-bit kernel differences, amplified chaotically along a trajectory,
move a cell by up to about 0.08 AOCC (re-baseline run 36228301268; on the
laptop `OPENBLAS_CORETYPE=SandyBridge` changes 107/120 rows of a family
screen).  **A paired comparison is valid only when both sides ran in the
same FP environment, i.e. with the same `fp_env_id`.**

*   **The pin** (`panobbgo/fp_env.py`).  `OPENBLAS_CORETYPE=Haswell`
    and `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"`, the
    AVX2 kernels every x86 runner has, plus `OPENBLAS_L2_SIZE=2048`
    (below), plus `ATEN_CPU_CAPABILITY=avx2`,
    `MKL_CBWR=AVX2`, `MKL_ENABLE_INSTRUCTIONS=AVX2` and
    `ONEDNN_MAX_CPU_ISA=AVX2` for torch (the BO baselines; harmless
    without torch).  **`import panobbgo` sets them** when numpy is not
    loaded yet (an import-time side effect of the package); the entry
    points (`benchmark_harness.py`, `scripts/ioh_benchmark.py`,
    `scripts/ioh_smoke.py`, the `benchmarks/` screens) also import
    `panobbgo.fp_pin` before anything else (a test checks the order), and
    `scripts/rebaseline.py` pins in `main()`.  Child processes inherit it
    (the `--jobs` workers, solver subprocesses, the IOH worker).  If numpy
    is already loaded, the pin leaves the environment alone, so a process
    and its workers never differ; `tests.yml` and the re-baseline
    `measure` job therefore also set the variables job-wide.  It applies
    on Linux x86-64 with AVX2/FMA only.  **Opt out** with
    `PANOBBGO_FP_PIN=0`.  On the laptop (AVX2, Haswell kernels anyway)
    pinned and unpinned runs are bit-identical (2026-09-26: family screen
    free, seed 42, dims 2/5, 120 rows; composite quick).  The torch path is
    capped but **not verified** bit-identical across runner classes
    (`TODO.md`).
*   **OpenBLAS 0.3.34 on AVX-512 Zen 4 hosts.**  OpenBLAS 0.3.34 rewrites
    the GEMM blocking (P/Q) of the *forced* kernel table when the host's
    CPUID reports AMD, a 1 MiB L2 and AVX-512 (the AMD EPYC 9V74 runners
    that expose AVX-512; about one runner in four in September 2026).  With
    the Haswell pin, `dgemm` of a few hundred rows (`A @ B` at
    1002x496x496, `lstsq`, `svd`, `qr`; e.g. feature logging's quadratic
    fit at `d >= 30`) then segfaults in `dgemm_kernel_HASWELL` (stack
    overflow), also single-threaded, and GEMMs with some K give other
    bits than on every other host (OpenMathLib/OpenBLAS#6013, #6021; the
    0.3.35 fix only covers `NO_AVX512` builds, so numpy's wheels keep the
    override).  The override requires `l2_kb == 1024`, so the pin sets
    `OPENBLAS_L2_SIZE=2048`: no crash, and GEMM / `lstsq` / `eigh` digests
    identical on EPYC 7763, EPYC 9V74 (with and without AVX-512) and Xeon
    runners, with and without the variable elsewhere (2026-09-27,
    experiment PR #371).  The variable is not in `fp_env_id` (it restores
    what the pin already meant).  `fp-check.yml` also compares digests of
    such large GEMM / `lstsq` / `eigh` results across its runners
    (`scripts/fp_blas_digest.py`).  The current references (§61) ran with
    it; dropping it once upstream is fixed is a `TODO.md` item.
*   **The record.**  Every result file carries `fp_env` (CPU model,
    avx2/fma/avx512f, the loaded BLAS libraries with version and kernel
    `architecture`, numpy's active SIMD targets, numpy/scipy/libc/Python
    versions, the pin variables, torch's version and CPU capability when
    torch is loaded) and `fp_env_id`, a hash of the fields that decide the
    numbers (BLAS kernels and versions, numpy SIMD targets, numpy/scipy
    versions, libc, Python `major.minor`, machine; not the CPU model).  So
    the laptop (glibc 2.43) and the runners have different ids even where
    their numbers agree.  Family-screen rows carry `fp_env_id` per row.
    `python -m panobbgo.fp_pin` prints the record for this machine; a
    failure to collect it records `None` and never loses a run.
*   **The checks.**  `benchmark_harness.py compare` and `ioh_benchmark.py
    compare` warn when the ids differ and, with `--fail-on-regression`,
    exit 2 (a file without the record only warns); `family_screen.py
    from=` warns when the rows mix ids; `rebaseline.py aggregate` refuses
    to merge shards of one suite with different ids unless
    `--allow-mixed-fp` (the merged file then carries `mixed:<ids>`), and
    records the ids in `ref_MANIFEST.json` (`fp_env_ids`, `fp_env`) and
    `SUMMARY.json`.
*   **Verification.**  `.github/workflows/fp-check.yml` (manual) runs the
    same screen (families free, seed 42, dims 2/5) on 8 runners, prints
    `lscpu`, and its last job (`scripts/fp_check.py`) asserts that all 8
    are bit-identical and lists each job's CPU and `fp_env`
    (`-f pin=0` shows the unpinned spread).

## Evidence for a PR

*   Say what was measured, how, and what was not.  Call unmeasured claims
    unmeasured.
*   **Development speed first** (Harald, 2026-09-26).  Panobbgo is in
    development mode with no outside users, so changing a default needs no
    extra gate.  No `--standard`/`--full` runs before merging.
*   **Bug fixes** land without a benchmark.
*   **Improvements** land on any real evidence: a quick paired multi-seed
    comparison (`harness_ioh.paired_seed_stats`) — quote delta, CI and
    wins/n.
*   Either way, a **review agent** checks the PR before merge
    ([process.md](process.md#review-and-merge)); lean on reviews, not on
    long benchmark runs.
*   Two rules stay because they were learned the hard way:
    *   **The best spec of a multi-spec screen is a selected maximum.**
        Re-check it on fresh seeds before believing its margin
        (DISCOVERY §30: +0.050 on 3 seeds became −0.006).
    *   **Variants of one arm share a `StrategySpec.seed_name`**, otherwise
        the A/B carries full run-to-run variance and a parameter that is
        never read still shows a delta (DISCOVERY §18).
*   Measured null floor on a 3-seed standard-battery mean: **±0.05** for a
    CMA-ES spec, **±0.03** for a DE arm.  Smaller deltas are a direction,
    not an effect.  A claimed effect also needs a mechanism: which code path
    reads the parameter?

## Composite harness

```bash
uv run python benchmark_harness.py run --quick --output before.json   # on master
uv run python benchmark_harness.py run --quick --output after.json    # with the change
uv run python benchmark_harness.py compare before.json after.json --statistical --fail-on-regression
```

*   `--quick`: 3 problems × 2 strategies × 3 reps × 75 evals (~30 s);
    ±0.02 is noise, re-run at `--seed 43` before trusting a small delta.
*   `--standard`: 7 × 8 × 5 reps × 200 evals (minutes).
*   `--full`: 10 × 12 × 10 reps × 500 evals (~1 h).
*   `--baselines` adds `Baseline_Random`, `Baseline_SciPyDE`,
    `Baseline_SciPyAnneal` as an absolute reference
    (`panobbgo/harness_baselines.py`).  The external baselines — pycma
    IPOP/BIPOP, Nevergrad NGOpt/CMA/TwoPointsDE, Optuna CMA-ES/TPE
    (`uv sync --extra baselines`) — join only when `--strategies` names
    them, e.g. `--baselines --strategies Baseline_NGOpt`; the same works for
    `ioh_benchmark.py run` (guide, "External libraries").
*   The expensive-track baselines — BoTorch qLogEI, TuRBO-1, SMAC3
    BlackBox, Py-BOBYQA (`panobbgo/harness_baselines_bo.py`,
    `uv sync --extra dev --extra baselines --extra baselines-bo`, CPU
    torch) — join the same way (`Baseline_BoTorch_qLogEI`,
    `Baseline_TuRBO1`, `Baseline_SMAC_BB`, `Baseline_PyBOBYQA`; the list
    `BO_BASELINE_NAMES`, while `EXTERNAL_BASELINE_NAMES` stays the cheap
    track).  Meant for small budgets: run them with
    `ioh_benchmark.py run --budget-multiplier 20` (or 100) and the virtual
    clock.  GP fits make a dim-10, budget-200 run take 5–20 min (BoTorch
    qLogEI about 15–20 min, on the async virtual clock at any q); size
    runner jobs by the guide ("Expensive-track baselines").  They are
    exempt from every per-run wall timeout (`benchmark_harness.py`,
    `ioh_benchmark.py --timeout`), and `compare` refuses to gate across
    batteries or budgets (`standard` vs `standard-b20`).  SMAC has
    no batch acquisition (report it at q = 1); Py-BOBYQA is sequential
    (one point in flight at any q).  HEBO and PDFO do not install under
    numpy 2.5 / Python 3.14 and are left out.
*   `--randomize --randomize-iteration N` uses parametrically randomised
    instances; the same `N` gives the same instances
    (`panobbgo/harness_randomized.py`).
*   `--no-sync-eval` opts into the threaded evaluator; `compare` warns when
    the two sides differ.  The library default (`Config.sync_evaluation`)
    stays asynchronous.
*   `compare --statistical` bootstraps a 95 % CI on the composite delta and
    accepts iff delta > 0.005, the CI lower bound > 0 and no
    (problem, strategy) pair regresses by more than 0.05
    (`panobbgo.harness.statistical_accept`).  The bootstrap is paired when
    both sides have the same rep count; `--paired` / `--unpaired` force it.

Score reading: 1.0 = solved at evaluation 1, 0.7+ strong, 0.3 weak, 0.0
never within tolerance.  Per-pair metrics: `success_rate`, `ert`,
`best_func_distance`, `median_func_distance`.

Key files: `panobbgo/harness.py`, `benchmark_harness.py` (`run`, `score`,
`compare`, `list`), `tests/test_harness*.py`.

## IOH / MA-BBOB and families (AOCC)

`scripts/ioh_benchmark.py` with `panobbgo/harness_ioh.py`.  The IOH
batteries need the isolated worker venv (`cd tools/ioh_worker && uv sync`,
see `tools/ioh_worker/README.md`); without it the IOH tests skip.

```bash
uv run python scripts/ioh_benchmark.py run --quick --baselines
uv run python scripts/ioh_benchmark.py run --standard --baselines --output ioh_before.json
uv run python scripts/ioh_benchmark.py compare ioh_before.json ioh_after.json
```

The same CLI runs generated problem families (`panobbgo/harness_families.py`,
no worker venv): `--families` (5 families × dims 2/5/10 × 3 instances),
`--families-constrained` (4 families × dims 2/5, 1–3 constraints active at
the optimum, AOCC on `f + 100·cv`) and `--families-quick` (smoke test).
Multi-seed screens: `benchmarks/family_screen.py`, `portfolio_screen.py`,
`arm_sweep.py`, `oracle.py` (guide, "Per-arm sweeps").  `family_screen.py`
also has `preset=shapes` (BBOB f6/f7/f12/f21/f24 × dims 2/5/10) and
`preset=failure` (failure regions where evaluations crash or time out,
`lib.families.FailureRegion`; failed calls are spent budget) and
`preset=wide` (opt-in, `make_wide_battery`: 15 families × dims 2/5/10 —
separable, conditioned, non-quadratic, kinked, plateaus, deceptive, weak
structure, low effective dimension, a boundary optimum; every optimum at
least 0.3·B·√d from the box centre — for `levy_embed` at least
min(0.3, 0.48·√(k/d))·B·√d, 0.3 at d 2/5/10; DISCOVERY §68).  In every IOH
and family run, a run that stops by itself below its budget (every arm
stopped producing) is scored on its short trace but marked `EndedEarly` in
`IOHRunRecord.error`, next to crashed and timed-out runs in the summary.

**Dimensions 30/40 (opt-in).**  The frozen presets keep their dims; every
family preset takes `dims=30,40` in `family_screen.py`.  New presets:
`ioh_benchmark.py run --large` (MA-BBOB, d 30/40, instances 0–2, 500·d),
`--families-large` / `family_screen.py preset=large` (free + shapes
families at d 30/40), and `--largescale` (plain BBOB f2/f8/f10/f15/f21 at
d 80/160, 500·d; full rotations, so not comparable with COCO's
`bbob-largescale` numbers).

*   **The largescale slice is scored on a wider AOCC range, targets
    `[1e-8, 1e6]`** (`log_hi = 6`, stored in the battery and in every
    result file): with the standard `1e2` bound CMA-ES scored exactly 0 on
    f2/f10/f15 at d = 80 and on four of five functions at d = 160.  Its
    numbers are not comparable with standard-bound ones; `compare` sees
    the bounds in the files.
*   **Resolution limit at d 30/40:** at 500·d CMA-ES still scores 0 on
    the ellipsoid and Lunacek families at d = 40 (never below `1e2`).
    Those cells rank nothing; read the large presets per family.
*   **Not for d ≥ 30:** the GP, QuadraticWLS and `Nearby(quadratic=True)`
    heuristics (a Nearby quadratic fit takes 7–77 s and up to 1 GB per new
    best at d = 160).  `ioh_benchmark.py` refuses `--legacy` (the composite
    registry, which has them) with the large and sealed batteries.
*   **BLAS is pinned to one thread** for every AOCC run
    (`local_run.BLAS_THREADS`, recorded as `blas_threads` in the results).
    At d ≥ 80 a seeded result depends on the OpenBLAS thread count
    (CMA-ES's `eigh`), and an unpinned pool is 7–70× slower under load.
    At d ≤ 40 pinned and 16-thread runs are bit-identical (checked
    2026-09-26: 69 runs, both tracks, d 2/5/40, 500·d).
*   **Cost** (2026-09-26, 16-core laptop, `nice -n 15`, `sync_eval`, one
    BLAS thread, light load; one run per `make_ioh_strategies` spec): at
    d = 40 and 500·d (20 000 evaluations) 1.3–3.4 s on the families and
    6.6–8.6 s on MA-BBOB (0.07–0.17 and 0.3–0.45 ms per evaluation); BBOB at
    500·d takes ≈ 6 s per run at d = 80 and 20–42 s at d = 160.  Per
    strategy and seed: large presets ≈ 1–3 min, the largescale slice
    ≈ 7–10 min.

**Real-world set** (opt-in, `panobbgo/lib/realworld.py`,
`panobbgo/harness_realworld.py`): 19 CEC 2020 real-world constrained problems
(RC01u, RC02u, RC03–RC05, RC09, RC10, RC15–RC21, RC23, RC25, RC28, RC29,
RC32; dims 2–14), `run --realworld` (500·dim; `--realworld-problems RC17 ...`
for a subset, `--budget-multiplier N` for another budget) and
`--realworld-quick` (smoke).

*   AOCC is on the **feasible relative gap** `(f - f_best)/|f_best|` over
    targets `[1e-8, 1e0]` (`log_hi = 0`); infeasible points (CEC rule:
    `g <= 0`, `|h| <= 1e-4`) are no progress.  Not the families' penalty
    value, which an infeasible point can undercut on a real problem.  The
    result carries `scored = "relative_feasible_gap"` (other tracks:
    `"objective"`), and `compare` refuses a different `scored` or bounds.
*   Each record adds `feasible`, `best_violation` (CEC `nu`) and
    `first_feasible_eval`; the summary has a per-problem table.
*   **RC01u/RC02u are unguarded variants**: they crash (`EvaluationCrashed`)
    where their logarithms are undefined (~31 % / ~50 % of the box), which
    the reference code guards against, so their run statistics are not
    comparable with published CEC 2020 results.
*   Resolution limit at 500·dim: RC01u and RC02u are rarely made feasible,
    and most strategies score 0 on RC03, RC16 and RC23 as well.  RC04/RC05's
    best-known values use the equality tolerance (exact equalities cap the
    gap at 4.6e-4 / 1.4e-5).
*   **Baselines on constrained problems** (this track and
    `--families-constrained`) minimise `f + 100·cv`, the default constraint
    handler's scalar surrogate (`get_penalty_value`; the handler itself ranks
    by `(cv, fx)`) via `harness_baselines.penalized_value`, not the
    bare `f`; unconstrained problems are bit-identical.  This changed the
    baselines' numbers on the constrained families (2026-09-26).
*   Not in any preset, not in `scripts/rebaseline.py` (a follow-up in
    `TODO.md`), not in the sealed set yet.  Background and per-problem
    verification: guide, "Real-world problems (CEC 2020)".

**Parallel behaviour (virtual clock).**  `--virtual-workers Q` runs every
strategy on a deterministic simulation of Q workers
(`panobbgo/virtual_clock.py`, `evaluation.method = "virtual"`; no real
waiting, bit-reproducible) and scores `aocc_time` (AOCC over virtual time,
horizon budget/Q mean durations) next to `aocc`.  Benchmark at
q ∈ {1, 4, 16, 64}, one output file per q, the same q, duration model and
policy on both sides of a compare (`compare` warns on a mismatch and refuses
to gate):

```bash
for q in 1 4 16 64; do
  uv run python scripts/ioh_benchmark.py run --families --virtual-workers $q \
      --duration lognormal --output virtual_q$q.json
done
```

The default `--virtual-policy async` decides at every completion and asks the
strategy for at most the free workers (`StrategyBase.request_cap`; q = 1:
strictly one call at a time) — the pull-when-free policy the real
asynchronous loop runs too (`evaluation.async_policy: pull`, the default;
`legacy` keeps the old `jobs_per_client` sizing).  `--virtual-policy
sync` is a regression mode: with q = 1, `--duration constant` and
`dask.local.n_workers = 1` it reproduces the `sync_eval` run exactly (then
`aocc_time == aocc`).  Failed and timed-out calls count as spent evaluations
in both metrics.  Durations are common random numbers per cell (base seed,
problem, dimension, instance, rep; not the strategy), so the i-th dispatch of
a cell takes the same time for every strategy (`"durations": "crn"` in the
files; older virtual-clock files are not comparable).  The ask/tell
external baselines run on the same clock; the SciPy baselines get no
`aocc_time`.  Metric, model and the metric's caps
across q: guide, "Parallel behaviour on a virtual clock".

## Expensive-track measurement

`.github/workflows/measure.yml` (manual; engine `scripts/measure.py`) is the
roadmap §5.2 measurement: panobbgo against the incumbents at small budgets
with q parallel workers.  The family track at 20·d and 100·d (preset
`free`, d 2/5/10; `failure`, d 2/5, on request), on the virtual clock
(async policy, log-normal durations, sigma 0.5, common random numbers) at
q ∈ {1, 4, 16, 64} with q ≤ bm (so q = 64 at 100·d only), 5 seeds by
default.  Scores: AOCC over evaluations and `aocc_time` over virtual time.

```bash
gh workflow run measure.yml                                     # the full default grid
gh workflow run measure.yml -f seeds=1 -f dims=2 -f qs=1,4 \
    -f extra_units='SMAC.free.b20.q1.d10.s42.i0;qLogEI.free.b100.q64.d5.s42.f0'   # smoke + calibration
gh workflow run measure.yml -f presets=failure                  # the failure preset
gh workflow run measure.yml -f seeds=3001,3002,3003,3004,3005,3006,3007,3008,3009,3010,3011,3012 \
    -f budgets=100 -f qs=4,16,64 -f groups=core,qLogEI,TuRBO1,SMAC,trq   # the opt-in candidates' confirmation (TODO)
gh workflow run measure.yml -f seeds=4001,4002,4003,4004,4005,4006,4007,4008,4009,4010,4011,4012 \
    -f presets=failure -f battery_seed=20260928 -f budgets=100 -f qs=1,4,16,64 \
    -f groups=core,qLogEI,TuRBO1,SMAC,trq                        # failure preset on a fresh battery (TODO §2 (d))
python3 scripts/measure.py plan --seeds 5 | python3 -m json.tool   # the matrix, locally
python3 scripts/measure.py cost --presets wide --qs 1,4             # estimated runner-hours per group
```

*   **The `wide` preset** (opt-in, `presets=wide`; the default stays
    `free`).  15 families (`harness_families.WIDE_FAMILIES`, DISCOVERY §68),
    d 2/5/10, 3 instances: a unit is 3× a free unit.  Families that share a
    label with the free preset are the free instances, except where the
    preset's minimum distance of `x_opt` from the box centre redrew it (7 of
    45).  The full default grid on `wide` with the GP groups is about 444
    estimated runner-hours and over 256 shards, so `plan` refuses it; the
    reduced grid of §68 (q ∈ {1, 4}; qLogEI at 20·d only, in a dispatch of
    its own) is about 109.  `measure.py cost` prints the estimate of any
    grid (same arguments as `plan`).

*   **The battery seed** (`-f battery_seed`, `measure.py plan
    --battery-seed`; empty = `harness_families.DEFAULT_BATTERY_SEED`,
    20260910, the fixed development battery of record: every `measure.py`
    run before this option, and the family presets' default elsewhere).  The base
    seeds (`-f seeds`) move only the optimisers' and the durations' streams;
    the problems — every optimum, rotation, failure region, constraint —
    come from the battery seed.  So a run on the default battery measures
    over optimiser seeds on the same 3 instances per family and dim that
    everything so far was tuned on; a blind test of a change tuned on them
    needs a **fresh battery**: another battery seed, for any preset.  A
    unit on it carries the seed in its id and file name
    (`trq.failure-20260928.b100.q1.d2.s4001`); a default-battery unit is
    spelled as before (a test pins its instances bit-identical).  Every
    group of one dispatch runs on the same battery, and the per-run seeds
    do not depend on it, so the pairing across groups (CRN, `seed_name`)
    holds on any battery; `aggregate` keeps cells of different batteries
    apart (cell `failure-20260928/d2/b100/q1`) and the summary header names
    each preset's battery seed.  The Holm family is every headline cell of
    one aggregate, so aggregate a run whose Holm family is pre-declared on
    its own battery by itself.  Seeds used so far: 20260910 (default),
    20260927 (§69.4's fresh wide battery, local), 20260928 (the failure
    confirmation, TODO §2 (d)); the sealed seed is refused when a unit runs (the library's check).  Pick an unused
    one for the next blind test.
*   **Units and shards.**  A unit is one strategy group on one (preset,
    bm, q, dim) cell, one battery and one base seed, optionally one instance index of
    every family (`.i<j>`) and/or one family (`.f<k>`, the k-th in battery
    order).  `plan` splits a unit that would not fit a shard: by instance
    first, by family where an instance is still too long (all three
    instances of a family are one round on a 4-core runner, the five
    families of an instance two), then into single runs.
    The `core` group — the `make_ioh_strategies` specs, pycma IPOP/BIPOP,
    NGOpt, Optuna CmaEs/TPE and Py-BOBYQA — runs in one process; the GP
    baselines (qLogEI, TuRBO-1, SMAC) in shards of their own.
    `groups=all` is these four.  The **opt-in `trq` group** (never in
    `all`; the name is historical) runs the **opt-in candidates**: the
    trust-region specs (`harness_ioh.make_trust_region_strategies`:
    `RoundRobin_TRQ`, `Blocks_warm_CMAES_JSO_TRQ`, `RoundRobin_COBYQA`,
    DISCOVERY §66; `RoundRobin_TRQ_r05`, §69.5's `radius_init` 0.5 — start,
    restart and tabu radius — on `RoundRobin_TRQ`'s RNG streams;
    `RoundRobin_TRQ_fa`, §71's failure-region candidate on the same
    streams: `avoid_poison=True` with the `FailureModel` filter, §71.4's
    winning `+fm`) on exactly the core
    cells and seeds, with the same instances and CRN durations (the duration
    stream is per cell, not per process), in `trq-NN` shards packed like
    core's.  `all` stays the measurement of record so the default grid, its
    cost and the specs its headline is compared with do not change when a
    candidate is added.  A comparison
    across jobs is an ordinary sample (a different host is an equally valid
    one); every result file records the host's CPU (`/proc/cpuinfo`,
    `lscpu`) and `fp_env_id` (the FP pin), as
    reproducibility metadata.
*   **Coverage.**  SMAC runs at q = 1 only (no batch acquisition).  A GP
    baseline runs on a cell only where one run at q = 1 is estimated at most
    an hour on a runner — everything but d = 10 at 100·d for qLogEI and SMAC,
    and SMAC at d = 5, 100·d (pinned by tests).  Coverage does not depend
    on q, so the pool (below) is the same in every q cell.
*   **Cost model** (`RUNNER_SECONDS` in `scripts/measure.py`).  Runner
    seconds of one run per group and (d, budget, q), the **90th percentile**
    over the 75 runs of each cell of run 36274781342 (2026-09-26; 4 runs at a
    time on a 4-core runner, mostly AMD EPYC 7763, the slowest class seen),
    plus the smoke run's two qLogEI calibration units.  A few p90 values
    (seconds; d = 2 / 5 / 10 at 20·d → 100·d, q = 1):

    | group | d = 2 | d = 5 | d = 10 |
    |---|---|---|---|
    | qLogEI | 28 → 334 | 194 → 2527 | 695 → — |
    | TuRBO-1 | 19 → 136 | 39 → 275 | 137 → 862 |
    | SMAC | 42 → 188 | 106 → — | 1391 → — |

    qLogEI grows with q (d = 5, 100·d: 2527 / 2916 / 3089 / 4330 s at
    q = 1 / 4 / 16 / 64), TuRBO shrinks (d = 10, 100·d: 862 / 334 / 174 /
    99 s); the core group (all its specs on one instance) takes 1 to 52 s.
    A unit is estimated at `ceil(runs / 4)` rounds of that plus 30 s; over
    that run this over-estimates the unit walls by 1.56× in total and
    under-estimates none (the laptop-based table it replaced, #378, was 2–4×
    too low for the GP groups).  Cells outside the table extrapolate from
    the same dimension with `(budget / b)^1.6`.  To recalibrate, fit the p90 of the per-run
    `elapsed_s` of a run's unit files (the summary's `s/run` columns are
    means).  Only units with at least as many runs as the runner has cores
    measure under the four-way contention the table assumes: the units of a
    shard run one after the other, so a split unit of one to three runs (a
    `.f<k>` or `.i<j>.f<k>` unit, grid or calibration) runs faster than the
    table says and must not feed it unscaled.  The failure preset has no
    measurements of its own: its estimates are the free preset's numbers
    for the same (group, d, budget, q).
    The **`trq` row is an estimate**, not a runner measurement: the laptop
    p90 of one run (seed 42, 15 runs per cell, 4 processes, niced) of the
    first three specs on one instance (`TRQ_LAPTOP_SECONDS`, 0.8–8 s) plus
    that of the two later candidates (`CANDIDATE_LAPTOP_SECONDS`, 0.07–2.7 s,
    measured 2026-09-28; `RoundRobin_TRQ_r05` is most of it) and of §71's
    two (`FAILURE_CANDIDATE_LAPTOP_SECONDS`, 0.1–10 s, measured 2026-09-28
    on the free and the failure grid, the larger of the two per cell — the
    failure preset is dearer where the model works, d2/100·d/q1 3.5 s), times
    `TRQ_RUNNER_FACTOR` = 4 (the top of the 2–4× runner/laptop ratio seen
    elsewhere), so 4–84 s a run.  Five seeds of the free grid are 105 units
    in 7 shards, about 3.4 estimated runner-hours; the default grid does not
    change (140 shards).  Recalibrate it from the first run's `s/run`.
*   **Cost.**  `plan` packs the units into shards of at most 90 estimated
    minutes (`--target-minutes`; core shards 30) on a 4-core runner and
    **refuses** (exit 2, the plan job fails) a plan with any shard above
    the target, with one error line per refused unit — including extra
    units, which are split and packed like the grid's, per group, in
    `extra-NN` shards of their own.
    The default grid (5 seeds, free preset) is 140 shards, the longest
    estimated at 90 min, about 155 estimated runner-hours (the plan's job
    summary prints these for every run).  `max-parallel: 16` leaves 4 of
    the 20 concurrent jobs of a public repository to PR CI.  The `Measure`
    step stops at 140 minutes, the job at 150: a slow runner or a one-round
    unit waiting for its slowest run has room.  Each unit's file is written
    atomically when it finishes, so a cut job still uploads what it did.
*   **Analysis** (`measure-summary`: `summary.md`, `summary.json`,
    `plan.json`; artifacts only, no release):
    *   **Pre-declared headline:** `Blocks_warm_CMAES_JSO` (the sharing
        portfolio accepted at low budget) against the pool's best, on AOCC
        at q = 1 and on `aocc_time` at q > 1, Holm-adjusted over the cells.
        The other panobbgo specs are secondary — the opt-in `trq` specs
        too, when their units are aggregated with core's: never in the
        pool, never the headline, shown in the headline table's *best
        other panobbgo* column and in the per-cell tables.
    *   **Without the ellipsoid family** (descriptive): a second headline
        table on the common runs minus the ellipsoid instances (the free
        preset's one exactly quadratic family, which a quadratic model
        solves exactly and which can decide a five-family mean alone,
        DISCOVERY §66; every `ellipsoid_*` family is dropped too, such as the
        failure preset's `ellipsoid_fhs_crash`), the pool's best re-selected on them
        (`summary.json`: `ex_ellipsoid` per cell).  Unadjusted and outside
        the Holm family, which stays the headline spec vs the pool's best
        over all families.
    *   **Secondary specs against the headline spec** (descriptive): every
        other panobbgo spec, the `trq` group's opt-in candidates included,
        paired over seeds with `Blocks_warm_CMAES_JSO` on the cell's common
        runs, on the headline metric and on AOCC (t-CI95, wins/seeds, and
        *equal*: the pairs with exactly equal nonzero values, so a variant
        that shares the headline's `seed_name` shows where its option acts at
        all — ties at 0 are counted apart, equality holds within one FP class
        (`(FP)` marks pairs across two), and for a spec on RNG streams of its
        own *equal* means nothing;
        `summary.json`: `vs_headline` per spec).  The groups pair across
        jobs: a key is (seed, family, instance), the instances and CRN
        durations depend on the cell and seed only, the RNG streams on the
        `seed_name`.  Unadjusted and outside the Holm family.  This table
        judged the §72 gate against the headline spec (DISCOVERY §73).
    *   **Variants against their base spec** (descriptive): every panobbgo
        spec that draws another spec's RNG streams (its `seed_name`) is
        paired with that spec, in the same format (`summary.json`:
        `base_spec` and `vs_base` per spec; the markdown table *Variants −
        their base spec*): `RoundRobin_TRQ_r05` and `RoundRobin_TRQ_fa` −
        `RoundRobin_TRQ`, so the delta carries only the option, and *equal*
        = n where the option does not act (the failure filter on the free
        preset, §71.5).  The headline spec's
        variants (`_TRQ`, `RegimeGate_oracle`) have it too but stay in the
        table above, which is the same comparison.  The base comes from the
        `rng_identity` map each unit file records (`measure.py run`); a file
        written before it was recorded falls back to the registries' current
        `seed_name`, and for a spec no group runs any more to
        `measure.RETIRED_SPECS` (`Blocks_warm_CMAES_JSO_dimbudget`, the §72
        gate's opt-in variant until §73, in runs 36418128133 / 36418132989;
        `RoundRobin_TRQ_aware`, TRQ's failure handling until §77, in runs
        36535041375 / 36535045456).
        Unadjusted and outside the Holm family.
    *   **The pool** of a (preset, dim, bm): the externals that ran in
        every q cell with no crashed or timed-out run (a q cell no external
        ran, e.g. only `trq`, does not count and has an empty pool itself).  Best-of is taken over
        it, so the reference does not change with q because a baseline is
        missing at some q.  SMAC (q = 1 only) and baselines outside the pool
        are reference rows; a cell is flagged when one of them scores above
        the pool's best.
    *   **Common runs:** every mean, best-of and Δ of a cell is taken on the
        (seed, instance) keys present for the headline spec and every pool
        member.  A missing unit (a cut shard) keeps its baseline in the pool
        and shrinks n; a cell below the plan is flagged (`n runs/plan`).
    *   A crashed run scores 0 on both metrics (`harness_ioh.time_score`); a
        run cut by a wall-clock deadline (none is set here) keeps its scores
        up to the cut; `EndedEarly` is scored and is not an error.
    *   **Calibration units** (`-f extra_units`) run only what the grid does
        not run already, are marked `calibration`, and are reported in their
        own section (s/run and scores per unit), never in the analysis.
    *   Δ per panobbgo spec against every external (`summary.json`; the
        markdown shows the pool's best and the two strongest others), per
        family against the pool's best, paired over seeds (t-CI95,
        wins/seeds).  The CIs are conditional on the fixed instances (the
        battery; a fresh battery seed draws new ones); with 5
        seeds, wins alone cannot be significant; the best-of is a selected
        maximum, which favours the baselines.
*   Aggregate a downloaded run locally with
    `gh run download <RUN_ID> --pattern 'measure-*' --dir measure-raw` and
    `uv run python scripts/measure.py aggregate measure-raw --plan plan.json --out-dir measure-summary`.

## Feature logging (training data for the selector)

`ioh_benchmark.py run ... --log-features [FRACTIONS]` records a feature dict
at budget checkpoints in every run record (`IOHRunRecord.features`), on the
IOH, family and real-world tracks (`panobbgo/features.py`; roadmap §3.4 and
§4 A).  Default checkpoints `0.05,0.1,0.2,0.4,0.7`; pass e.g.
`--log-features 0.1,0.5,1.0` for others.  Nothing learns from them yet.

```bash
uv run python scripts/ioh_benchmark.py run --families --log-features --output feats.json
```

*   **Off by default; default result files are unchanged** (no `features`
    key).  Refused on the sealed sets: features are training data.
*   **The run is unchanged**: a pass observer of the main loop
    (`StrategyBase.add_pass_observer`) reads the archive and the
    heuristics' state after each pass and draws from no shared random
    stream; `tests/test_features.py` checks bit-identical traces with
    logging on and off (sync, failures, virtual clock).  A checkpoint is
    recorded at the first pass boundary at or past `ceil(fraction·budget)`
    spent evaluations (`ctx.evals` is the actual count, `checkpoint` the
    nominal fraction).  External baselines have no main loop and record
    an empty list; a run that raises records `[]`.
*   **Provenance for counterfactual branches**: `ctx.pass`
    (`strategy.loops`), `ctx.dispatched`, `ctx.in_flight` and, on the
    virtual clock, `ctx.vtime`.  Replaying the seed to that pass reproduces
    the snapshot exactly (tested).
*   **Groups** (floats to 4 significant digits, `null` = undefined):
    *   `ctx`: dim, budget, evals, frac, evals / d, remaining / d, archive
        size, arms, q, noisy, constrained, plus the provenance above.
    *   `land` (ELA-lite on at most 500 evenly spaced points): Spearman FDC;
        nearest-better clustering after Kerschke et al. (`nbc_mean_ratio`,
        `nbc_sd_ratio`, `nbc_nn_nb_cor`, `nbc_dist_ratio_cv`,
        `nbc_nb_fitness_cor`, nearest better = strictly better);
        top-10/25 % dispersion; **rank-R²** `r2_lin` / `r2_add` / `r2_quad`
        (adjusted R² of models of the normalised ranks, not of `f`); the
        separability ratio; the fitted Hessian's condition (`log10_cond`)
        and share of positive eigenvalues; coverage of the box from 128
        fixed probes.  The full quadratic needs `2p` points
        (`p = 1 + 2d + d(d−1)/2`), from its own larger subsample above 500
        (d = 30 / 40: 992 / 1722), else `null`; a condition estimate near
        that limit is noisy and grows with d, and `coverage_ratio` of a
        uniform design grows with d too (boundary effects): compare both
        within one d.  `sep_ratio`, `log10_cond` and `hess_pos` are `null`
        unless `r2_quad > 0.05`.  The fits run in coordinates centred and
        scaled at the sample (standardised normal equations for large
        designs, `lstsq` on a near-singular factor), so a converged,
        clustered archive is fitted as accurately as a spread-out one.
    *   `traj`: rank progress rate, stall, recent improvements, failure
        share.
    *   `arms` (per heuristic): share, recent credit, best rank, and the
        "stuck locally" group — `spread` (per axis) and `spread_iso`
        (`det(Cov)^(1/2d)`, rotation-invariant), spread trend, novelty,
        revisit rate, region size — plus CMA-ES `sigma_rel`,
        `log10_cond_c` (on the box-normalised current covariance) and
        `restarts`.
*   **Ranks, not the metric**: features rank what the strategy observes —
    the noisy value on a noisy battery; constrained: feasible points by `f`,
    then infeasible ones by violation — not the tracker's metric (true
    value, penalty `f + 100·cv`, feasible gap): they describe what a
    selector can see at run time.  Landscape and arm features use average
    ranks (ties share a rank), so plateaus do not depend on the sampling
    order; only best-so-far and improvement detection use an ordinal order.
*   **Invariance**: every `f`-based feature is invariant to `a·f + b` and
    to monotone transforms; `x` is normalised to the unit box and distances
    divided by √d.  With equal box ranges, FDC, NBC, dispersion, linear /
    quadratic R², Hessian condition, `spread_iso`, novelty distances and
    revisits are invariant to rotation; the separability ratio, the
    per-axis spread / region and the coverage probes are not (tested).
    Never raw `f` or raw coordinates.
*   **Cost**: at d = 10 about 5–10 ms per checkpoint, 4–8 % of a portfolio
    run at 500·d on the (cheapest) family objectives and up to ~11 % for a
    lone CMA-ES arm; at d = 40 the quadratic fit on 1722 points takes
    ~0.15–0.2 s per checkpoint (2026-09-26, laptop, `nice`).  The landscape
    part is bounded by the subsample, but the coverage and per-arm features
    scan the whole archive, so the cost grows with the budget.
*   **Wall-clock deadlines**: with `--timeout` the logger's time counts
    toward the run's deadline like any other work in the run.

## Counterfactual selector labels (probe → select, roadmap §4 A)

`benchmarks/selector_labels.py run OUT.csv.gz [preset=wide] [dims=2,5] [bm=100] [qs=1,4] [seeds=3] [jobs=4]`
builds the training data of the learned selector (`panobbgo/selector_data.py`,
DISCOVERY §70): per task (instance, seed, q) a shared probe of 10·d
Latin-hypercube points, its features (`probe_features`: rank-based ELA-lite,
the f-scale meta-model R² of `features.fscale_features`, context), and every
arm of the menu `ARM_MENU_V0` continued from that probe archive
(`StrategyBase.preload_results`) to the budget on the virtual clock.  The
label is each arm's regret against the task's best arm (AOCC at q = 1,
`aocc_time` at q > 1, both on the remaining budget).
`benchmarks/selector_labels.py analyze IN.csv.gz` prints the label
distribution, the oracle vs single-best-arm headroom and the feature–winner
correlations.  Tasks are deterministic; the rows do not depend on `jobs`.

## The sealed test set

A held-out battery for **claims only**: 20 fresh MA-BBOB instances and
fresh instances of every family class, at d 2–40 (`panobbgo/sealed.py`).
It runs only through `ioh_benchmark.py`, never through a screen:

```bash
uv run python scripts/ioh_benchmark.py run --sealed --decision-seeds --output claim_mabbob.json
uv run python scripts/ioh_benchmark.py run --families-sealed --output claim_families.json
```

*   **Run it only to report a result or back a claim** (a README number, a
    paper table, "panobbgo beats X").  **Never tune, screen, select a spec
    or default, or train a model on it** — not even "just to check".
*   A number from it that steers a decision burns the set: log it, and
    draw a new sealed set (new reserved ids and seed in
    `panobbgo/sealed.py`) before the next claim.
*   **Unit of inference:** a claim is a paired comparison over base seeds
    (`paired_seed_stats`, the 12-seed decision roster) on *these*
    instances — it generalises over optimizer randomness, and over the 20
    MA-BBOB instances only as far as 20 draws allow.  Report it per
    dimension (the summary prints the per-d table), not only as a mean.
*   The harnesses print a warning banner whenever they run it, and mark
    the result and every run record `sealed` (a family result is named
    `sealed-…`).  The batteries take no knobs: `IOHBatterySpec` refuses
    any variant of the sealed spec (sub-selection, dims, reps, budget), the
    family harness refuses a partial or mixed sealed set, and the CLI
    refuses `--reps` and `--legacy`.  The re-baseline workflow never runs it.
*   Disjoint by construction: development ids must lie in
    `0 <= id < 2**20`, and `IOHBatterySpec`, `harness_ioh._run_one` and
    `scripts/ioh_smoke.py` refuse any other id outside the sealed battery.
    The window matters because `ioh` seeds BBOB sub-problems with
    `fid + 10000·id` in 32 bits, so ids alias modulo `2**28`; every sealed
    id's alias residues stay above the window.  The family battery seed is
    refused outside `make_sealed_families_battery()`.  A worker-gated test
    pins the sealed MA-BBOB problems (`f` at fixed points), so an `ioh`
    upgrade cannot change the set unnoticed (`tests/test_large_and_sealed.py`).
*   Cost at 500·d (one BLAS thread): ≈ 7 min (MA-BBOB) and ≈ 3–6 min
    (families) per strategy and seed.

## Official MA-BBOB instances

The head-to-head with published entries of the GECCO MA-BBOB Anytime
competition (rules: <https://iohprofiler.github.io/competitions/mabbob25>; d 2
and 5, `2000·d`, mean AOCC with bounds `1e-8..1e2`): `panobbgo/mabbob_official.py`,
worker kind `"MA-BBOB-official"`, `scripts/mabbob_compare.py`.

```bash
uv run python scripts/ioh_benchmark.py run --mabbob-official --baselines \
    --strategies RoundRobin_CMAES Blocks_warm_CMAES_JSO --seeds 42 --output tune.json
uv run python scripts/mabbob_compare.py compare tune.json --json-out cmp.json
```

*   **Not the `"MA-BBOB"` kind.**  The competition publishes 1000 instances as
    rows of three CSV files; `ManyAffine(instance=N)` is something else (no id
    up to 1100 matches a row), so `--full` and every other preset are not the
    official set.  In this kind `instance` is the row index.
*   **Data.**  IOHprofiler/IOHdata states no licence, so the CSV files are not
    vendored: `ensure_data` fetches `MABBOB_GettingStarted.zip` from a URL pinned
    to a commit, verifies each file's SHA-256 and caches them in
    `~/.cache/panobbgo/mabbob_official` (`PANOBBGO_MABBOB_DATA` overrides it).
    The parent sends the worker the row, so the worker reads no file.
*   **Develop on tune, once on held-out.**  The rows split 500/500 by salted
    SHA-256 of the index (`split_rows`, salt fixed in code).  Tune
    (`--mabbob-official`) is what we develop on.  Held-out
    (`--mabbob-official-heldout`) runs **once per frozen candidate**, to report
    it; a number from it that steers a decision burns the split, as with the
    sealed set.  `IOHBatterySpec`, `_run_one` and `IOHProblem` refuse a held-out row without
    `heldout=True`; a held-out dispatch takes exactly one seed and runs alone; a held-out battery has no knobs (no `--reps`,
    `--budget-multiplier`, `--log-features`, `--virtual-workers`, `--legacy`), and
    prints a banner.  This is a separate discipline from the sealed test set,
    which stays as it is.
*   **What the two splits can say.**  The entries may have been tuned on these
    same 1000 public rows, so their score may be optimistic against unseen
    instances.  That makes a held-out comparison conservative for us.  A tune
    comparison is not: we develop on those rows too.  Neither is a competition
    result, which is judged on new instances.
*   **Unit of inference.**  The comparison is over rows.  An entry has one run
    per row, so one seed for us is the like-for-like setting; with several
    seeds the tool averages per row first.
*   **Comparison.**  Per split, per dimension and on the per-row mean of both:
    mean AOCC, paired delta with a percentile bootstrap CI over rows, wins /
    losses / ties, and the delta by dominant BBOB function, by its COCO class,
    and attributed by weight over all rows.  It refuses other budgets or bounds,
    asynchronous and virtual-clock runs, and marks partial coverage as
    `PARTIAL ... not a result`.

**The metric.**  `official_aocc` is what `iohinspector` computes
(`transform_fval(df, 1e-8, 1e2)`, `get_aocc`): the best-so-far as a step function
over `[0, B]`, with the first value also over `[0, 1)`.
`ioh_runner.aocc` (a frozen contract, unchanged) is the plain mean over the `B`
evaluations.  They differ by exactly `(q(1) − q(B))/B` for the normalised score
`q`, at most `1/B`; on the entries' data the repo's is higher by 1.0–2.1e-4 at
d = 2 and 0.3–0.8e-4 at d = 5.  `official_from_repo_aocc` converts a stored AOCC
exactly, so `mabbob_compare.py` compares like with like.  All scores use `f(x)`,
which is what the IOH logger writes as `raw_y`: not `f(x) − f.optimum.y`, and
rounded to 10 decimals.  The optimum (4.5e-13 to 1.1e-10) is below the lower
target.  We do not round.  On a few replayed runs that made our score higher than
`iohinspector`'s by up to 1.8e-5 in one check and 4e-7 in another, far below any
difference this comparison can resolve.
Logged runs are cut at the budget and held at their last value to the end
(NeighborhoodAdaptiveDE logs up to 4050 / 10050, PSS stops at 369 at d = 2).

**Validation against `iohinspector` 0.0.8** on all four entries (2026-11-04; the
fixture `tests/data/mabbob_official_fixture.json` and the reference file pin it):

| Entry | d | `iohinspector` | `official_aocc` | Repo `aocc` |
|-------|---|---------------|-----------------|-------------|
| NeighborhoodAdaptiveDE | 2 / 5 | 0.866839 / 0.807771 | 0.866839 / 0.807771 | 0.867052 / 0.807856 |
| ERADS | 2 / 5 | 0.836957 / 0.751084 | **0.837120** / 0.751084 | 0.837332 / 0.751159 |
| PSS | 2 / 5 | 0.601940 / 0.511605 | 0.601940 / 0.511605 | 0.602059 / 0.511654 |
| ACA | 2 / 5 | 0.482176 / 0.327829 | 0.482176 / 0.327829 | 0.482274 / 0.327855 |

*   Per row, `official_aocc` and `iohinspector` agree to below 5e-16.
*   **ERADS d = 2 differs by 1.63e-4 because `iohinspector` loses one run.**
    Its loader filters `raw_y.diff() != 0` over the whole file, not per run.
    Row 452 is below the lower target from evaluation 1 and logs `0.0000000000`
    twice, and row 451 ends on the same value, so all its lines go and the mean
    is over 999 rows.  With row 452 removed the two agree.  We keep it, scoring 1.0.
*   **The self-reported PSS figures (figshare 26026381: 0.5911 / 0.4862) are of
    another run on other instances.**  Its notebook's formula on its own data
    reproduces them to all printed digits (0.5911357090 / 0.4861510330).  That
    data does not replay on the official rows but does on the CSV files inside
    the NeighborhoodAdaptiveDE zip, 20 of 20 sampled rows at both dims, and it
    evaluates up to 3685 points at d = 2 where the baseline's PSS evaluates 369.
    So there are at least two public 1000-row sets: use the baseline PSS here,
    never the self-reported figure.  Those CSV files in the winner's zip do not
    describe its own logged data, which is on the official rows.
*   **Replay.**  Evaluating every logged best `x` of every entry on the worker
    kind (`ioh` 0.3.22; the data is from 0.3.14 and 0.3.17) reproduces the logged
    best `y`, so the entries' rows are the official rows: all 8000 runs, relative
    error ≤ 3e-7 for `y > 1e-3`.  Below that the absolute error is ≤ 1.1e-10,
    except three runs of ERADS at d = 5 (rows 77, 532, 820: 2.9e-7, 1.2e-8, 3.5e-9;
    unexplained).  They enter no score: entries are scored from their logged values.

**The reference file** `benchmarks/references/mabbob_official_entries.json`
holds per-row official AOCC, source and attribution for
NeighborhoodAdaptiveDE (CC BY 4.0, Zenodo 15074959; named the 2025 winner, tuned
on 5d, by arXiv:2601.21511) and the three baselines of the getting-started
archive; the 2024 winner's data is one of those, probably ERADS, which no
source names outright.  Regenerate it with
`mabbob_compare.py build-reference` under `python -I`; it parses the downloads as
data and runs nothing from them.

**At scale**: the opt-in suites `ioh-mabbob-official-tune` and
`ioh-mabbob-official-heldout` of `rebaseline.yml` (next section; one seed per job,
four jobs per split).

**Calibration**: a score only compares with an entry's if the harness scores like
the competition, and agreeing with `iohinspector` on logged data does not show that
for runs made here.  `ioh-mabbob-official-calibrate` runs NeighborhoodAdaptiveDE's
published code (`panobbgo/third_party/`, CC BY 4.0, changed only by `np.inf`) through
the harness on the tune rows, as `Baseline_NeighborhoodAdaptiveDE`, and
`mabbob_compare.py compare` on `ref_ioh_mabbob-official_calibrate.json` prints the
delta against the entry.

The rule, fixed before the first run, on the 95 % CI of the delta in the `mean` row:

*   **Agree**: the CI lies inside ±0.01.  That is below the smallest gap this has to
    explain whose CI excludes 0 (`Baseline_pycma_BIPOP` +0.0123 in tune run 41873503735).
*   **Miss**: the CI excludes 0 and the delta is at least 0.01 in size.  It must be
    explained, with the harness the first suspect, but it is not proof by itself: the
    log may come from another version of the code (see the reference file).
*   **Inconclusive**: anything else, a CI too wide to tell.  More of our seeds do not
    help, since the log is a single run; the next step is a same-seed run of the entry
    under `ioh` directly and through the harness, which has no seed noise.

The seeds of the log are unknown, so a single row's delta is noise between two seeds;
only the mean counts.

What agreement covers: instance construction, the tracker, the score and the baseline
objective, on a DE that never leaves the box.  It does **not** cover the paths of
`RoundRobin_CMAES` (`StrategyBase`, sync batches, soft-budget replies) or
`Baseline_pycma_BIPOP` (the ask/tell driver).  An evaluation one of those made outside
the tracker would be free and calibration would still agree; that needs its own check.

```bash
gh workflow run rebaseline.yml -f suites=ioh-mabbob-official-calibrate -f seeds=42, -f release=none
```

## Comparability

Result files from before **2026-09-25** are not comparable with newer ones:
runs now stop at exactly `max_eval`, composite `success` means "tolerance
met within the budget", measurements run `sync_eval`, and module RNG streams
are keyed by master seed and module name (`StrategyBase.spawn_rng`), which
changed every seeded trajectory.  Three CMA-ES changes of 2026-09-27 break
comparability, where they bind, for every spec with a CMA-ES arm
(`RoundRobin_CMAES`, `Blocks_warm_CMAES_JSO`, `RegimeGate_oracle`, the
composite registry's CMA-ES entries, the screens and their variants):

*   **Active CMA is the default** (§60): `CMAES()` runs the guarded active
    update (`active=True, active_skip_repaired=True`); `active=False` (spec
    `RoundRobin_CMAES_positive`) is the old positive-only update.  Every
    CMA-ES trajectory changes.
*   **λ ≥ q on the virtual clock** (§63, `popsize_min_workers="auto"`): λ
    is raised to the worker count, capped at `max(λ_default,
    max_eval // 10)`.  Binds only where q exceeds the default λ (6 / 8 /
    10 at d 2 / 5 / 10), so never at q ≤ 4 or on the cheap track.
*   **Dispatched quorum and folded late offspring** (§64,
    `quorum="dispatched"`, `late_results="fold"`; the old rules are
    `"fraction"` / `"drop"`): before it, CMA-ES on the virtual clock ranked
    only the first μ arrivals of each generation and never ran the active
    update, so no panobbgo row of §62 (run 36274781342) is comparable.  On
    the cheap track only runs whose λ exceeds one synchronous request batch
    (10 points) change — after an IPOP restart, in BIPOP's large regime, or
    with an explicit `popsize` > 10 (`RoundRobin_CMAES` −0.0002…+0.0019 on
    the families, Blocks unchanged).

Two block-scheduler defaults of DISCOVERY §72 change the headline spec
where they bind (the gate since §73):

*   **`first_round_fill=True`** in `Blocks_warm_CMAES_JSO`,
    `RegimeGate_oracle` and `Blocks_warm_CMAES_JSO_TRQ`: it changes
    100·d d2/q64 and d5/q64, and 20·d d2/q16, for all three specs.  §67's
    `RegimeGate_oracle` units and the §66/§71 TRQ numbers go stale in
    those cells.  It never acts at q = 1 or without a request cap.
*   **`regime_gate="dim-budget"`** in `Blocks_warm_CMAES_JSO` (since
    §73; opt-in as `Blocks_warm_CMAES_JSO_dimbudget` from §72.8 until
    then, a name now gone from the registries): at d ≥ 10 and ≤ 500·d on
    an unconstrained problem, whenever the evaluator count is ≤ λ_default
    (10 at d = 10), it runs CMA-ES alone.  On the expensive track that is
    100·d d10 at q ≤ 10 (q 1 and 4 of the grid) and 20·d d10 at q ≤ 10;
    on the **cheap track** every unconstrained d ≥ 10 run at ≤ 500·d (a
    few synchronous evaluators, fewer than λ_default: of the re-baseline
    suites, `families-free` and `families-shapes` at d = 10; the IOH
    suites run d 2/5; also the sealed families at d ≥ 10, the d = 10
    noisy battery — the gate reads the table as noiseless, untested
    under noise —, `benchmarks/failure_screen.py`'s Blocks arms and the
    selector menu's Blocks arm when run at d ≥ 10), so **the §61 reference numbers of
    `Blocks_warm_CMAES_JSO` at d ≥ 10 no longer reproduce** (its d ≤ 5
    numbers and every other spec's do).  Every `Blocks_warm_CMAES_JSO`
    unit of the expensive track before §73 (§62, §65, §67, §72's runs) is
    the ungated spec in those cells.  `RegimeGate_oracle` (the oracle gate,
    otherwise the same config) and `Blocks_warm_CMAES_JSO_TRQ` do not
    change: the TRQ spec inherits the setting, but the gate is never
    applied to a spec with an arm the regime table does not name, and its
    runs are those of the ungated config (tested).  Unit files record no
    config, so an aggregate that mixes `Blocks_warm_CMAES_JSO` units
    from before and after §73 mixes the two specs in those cells: only
    the commit tells them apart.

Everywhere else these specs are bit-identical to before (§72.3,
`tests/test_blocks_dim_budget_fill.py`).

**`TrustRegionQuadratic(failure_aware=True)`** is the arm's default since
DISCOVERY §77.  It changes `RoundRobin_TRQ`, `RoundRobin_TRQ_r05` and
`Blocks_warm_CMAES_JSO_TRQ` on problems with failing evaluations only, so
their older numbers on the failure preset (§71, §77) are not comparable with
new runs; without a failure the runs are bit-identical.  The old
`RoundRobin_TRQ_aware` is what `RoundRobin_TRQ` is now.  Until then
`failure_aware=True` also skipped the poison zones of a `FailureModel`; that
is `avoid_poison=True` now, off by default.

Baselines on constrained problems minimise `f + 100·cv` since #358, so
their numbers before it on `--families-constrained` and on the
constrained half of `--families-sealed` are not comparable.

**Current references.**  Cheap track: release `rebaseline-2026-09-27`
(§61; active CMA, before §63/§64 and still used until the next
re-baseline; 12 seeds, every
suite incl. the external baselines and the shapes/failure families, one
`fp_env_id` across all 29 jobs; numbers in
`planning/results/2026-09-27/SUMMARY.json`).  Unpack it with
`scripts/rebaseline.py fetch` (next section).  Expensive track: none yet.
Older releases are history: `rebaseline-2026-09-26-run36265786623` (§56,
positive-only CMA-ES; still bit-identical for every spec without a CMA-ES
arm) and `rebaseline-2026-09-26-run36228301268` (§54, two runner FP
classes).

The cheap-track references predate the numpy 2.5.4 lock, so their
`fp_env_id` differs from that of new runs: `compare` warns and
`--fail-on-regression` refuses to gate until the next re-baseline.  A seeded
screen was bit-identical across the bump on the laptop only (§74).

## Re-baselining on GitHub runners

`.github/workflows/rebaseline.yml` (manual) re-measures the references:
composite quick/standard, IOH quick/standard, `ioh-external` (the IOH
standard battery plus the external baselines of the `baselines` extra,
pycma / Nevergrad / Optuna, selected by the extra their class names) and
the family screens (`free`, `constrained`, `shapes`, `failure`), sharded
over (suite × seed chunk),
27 jobs for 12 seeds.  Every shard is seeded, `sync_eval`, with no
wall-clock limit, so the numbers do not depend on runner speed.  Suites,
chunk sizes and the cost estimates behind them: `scripts/rebaseline.py`
(`ioh-external` ≈ 10 min per seed serially, dominated by NGOpt and Optuna
TPE at d = 5; 4 seeds per job).

```bash
gh workflow run rebaseline.yml -f suites=all -f seeds=12   # seeds: a count or '42,7'; -f ref=<sha>; -f release=...
```

**A/B suites** use the same machinery but are not references: they are
never part of `all` (`Suite.opt_in`), run only when named, and only with
`-f release=none` (the aggregated files stay in the run's
`rebaseline-references` artifact); the plan step refuses any other release
and a dispatch that mixes A/B and reference suites.  `ioh-cma-ab` (IOH
standard) and `ioh-cma-ab-bbob-b200` / `-b500` (`ioh_benchmark.py run
--bbob`: the 24 BBOB functions at d 2/5/10, instances 0/1) run
`RoundRobin_CMAES`, its DISCOVERY §57 variants
(`harness_ioh.CMAES_VARIANT_NAMES`: resample / reflect bound handling,
random first start, unguarded active CMA and, since §60, the old
positive-only update `RoundRobin_CMAES_positive`; opt-in by `--strategies`
name, sharing the flagship's `seed_name`; `RoundRobin_CMAES_active_guarded`
is left out of these suites because it is the default now, i.e.
`RoundRobin_CMAES` itself), Optuna CmaEs, its clip-only twin
`Baseline_Optuna_CmaEs_clip` (§57's reverse test: `n_max_resampling = 0`,
sharing Optuna CmaEs's seed; `harness_baselines.AB_BASELINE_NAMES`, in no
reference suite) and pycma BIPOP in the same jobs, so every comparison is
paired and in one FP environment:

```bash
gh workflow run rebaseline.yml -f suites=ioh-cma-ab,ioh-cma-ab-bbob-b200,ioh-cma-ab-bbob-b500 -f seeds=12 -f release=none
```

`ioh-mabbob-official-tune` and `ioh-mabbob-official-heldout` run the head-to-head
on the official rows ("Official MA-BBOB instances" above): `RoundRobin_Random`,
`RoundRobin_CMAES`, `Blocks_warm_CMAES_JSO`, `RoundRobin_JSO`,
`Baseline_pycma_BIPOP`.  They shard over rows as well as seeds
(`Suite.instance_chunks`; shard `01c03` is seed chunk 1, row chunk 3 of 4) and
`aggregate` merges the chunks of a seed.  One seed is the like-for-like setting,
and it costs 1.8 CPU-h per split (12.7 CPU-s per row, measured locally on 5 tune
rows), so 4 jobs of ~7 min on 4-core runners, ~20 min if a runner is 3x slower;
that is 0.5–1.3 runner-hours per split.  Analyse with `mabbob_compare.py compare`
on `ref_ioh_mabbob-official_h2h.json` (`ref_ioh_mabbob-official-heldout_h2h.json`):

```bash
gh workflow run rebaseline.yml -f suites=ioh-mabbob-official-tune -f seeds=42, -f release=none
```

The last job aggregates the shards into the reference files:
`ref_composite_<mode>_s<seed>.json` (for `benchmark_harness.py compare`),
`ref_ioh_<battery>.json` (multi-seed; compare against a run with the same
`--seeds`) and single-seed `ref_ioh_<battery>_s<seed>.json` (`ioh-external`:
`ref_ioh_standard_external*.json`), `ref_family_screen_<preset>.json` (`family_screen.py from=FILE`),
`ref_MANIFEST.json` (commit, seeds, failed shards, shard commands) and
`SUMMARY.json` (the numbers per suite: composite mean/min/max and per seed,
IOH and family mean AOCC and per spec, plus the release tag and URL).

**The raw `ref_*` files are not committed** (Harald, 2026-09-26; ~14 MB
per run).  They live in a GitHub release that the job creates:

*   **Tag** `rebaseline-<UTC date the run started>` (the earliest shard
    start) on the measured commit, marked *pre-release* and never
    *latest*, titled "Re-baseline <date> (reference data)".  The release
    notes carry the run id as a marker: a release with this run's marker is
    reused under whatever tag it has, so re-running the job never
    duplicates it.  A taken tag (another run's release, or a bare git tag
    such as the burned `rebaseline-2026-09-26`) gets `-run<RUN_ID>`
    appended; if that is taken too, the step fails.  An existing tag must
    point at the measured commit.  `-f release=<tag>` names the release
    explicitly (it must start with `rebaseline-`; a smoke test:
    `-f release=rebaseline-smoke-<date>`), `-f release=none` skips it.
    With `auto`, an incomplete run is not published (the step fails; the
    artifact is still uploaded): a shard that failed, a planned shard that
    left no result (timeout, lost runner, cancelled job — `aggregate
    --plan` compares against the matrix), or any `measure` job not
    `success`.  Publish it under an explicit tag if it is still wanted.  A
    local `publish` without a single run id needs `--tag` and has no
    fallback.  Only one aggregate job publishes at a time (`concurrency:
    rebaseline-release`); GitHub keeps one pending job per group, so a third
    queued run's aggregate cancels the pending one — its shard artifacts
    survive (aggregate and publish it locally, below).
*   **Assets**: `<tag>.tar.gz` (every `ref_*.json`, flat), and
    `ref_MANIFEST.json` and `SUMMARY.json` separately.
*   **Immutable.**  The repository has immutable releases enabled: once
    published, a release's assets cannot change, and **a deleted release's
    tag can never be used again** (this is how `rebaseline-2026-09-26` was
    lost; its data is under `rebaseline-2026-09-26-run36228301268`).  So
    `publish` creates a draft, uploads, then publishes; a re-run of the
    job resumes a draft and leaves a published release alone.  Do not
    delete a re-baseline release; a smoke-test release may be deleted
    (`gh release delete <tag> --cleanup-tag`), its name is then gone.

Commit only the small files: download the release into
`planning/results/<date>/` (`.gitignore` excludes the raw `ref_*` there)
and add `SUMMARY.json` and `ref_MANIFEST.json`.  `fetch` unpacks only
`<tag>.tar.gz` and never overwrites an existing `SUMMARY.json` or
manifest: identical copies are skipped, differing ones kept with a
warning.

```bash
uv run python scripts/rebaseline.py fetch rebaseline-2026-09-26-run36228301268   # -> planning/results/2026-09-26/
uv run python scripts/rebaseline.py fetch <tag> --dir /tmp/ref                  # anywhere else
uv run python benchmark_harness.py compare planning/results/2026-09-26/ref_composite_quick_s42.json after.json
```

Without the workflow (e.g. a job that failed after measuring):
`gh run download <RUN_ID> --pattern 'shard-*' --dir rebaseline-raw`, then
`scripts/rebaseline.py aggregate rebaseline-raw --plan plan.json` (the
matrix, `scripts/rebaseline.py plan --suites ... --seeds ... > plan.json`;
→ `planning/results/<UTC date>/`) and `scripts/rebaseline.py publish planning/results/<date> --target
<measured sha>`.  The job also keeps the aggregated directory as the
artifact `rebaseline-references` for 90 days.
