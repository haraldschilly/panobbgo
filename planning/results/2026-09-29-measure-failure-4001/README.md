# Failure preset on fresh seeds and a fresh battery (seeds 4001–4012)

DISCOVERY §77.  Two `measure.yml` runs, dispatched at commit c43c199 under the
rule Harald signed off on 2026-09-28, before the dispatch: battery seed
20260928, 100·d.

| Run | grid | units |
|---|---|---|
| [36535041375](https://github.com/haraldschilly/panobbgo/actions/runs/36535041375) | `failure`, d 2/5 × q 1/4/16/64; core, qLogEI, TuRBO1, SMAC, trq | 490, missing 2 (SMAC d2/q1 seeds 4008, 4009: job time limit), failed 0 |
| [36535045456](https://github.com/haraldschilly/panobbgo/actions/runs/36535045456) | `free`, d 2/5/10 × q 1/4/16/64; trq | 144, missing 0, failed 0 |

One `fp_env_id` (80ee2a0090c4).  **Raw data:** release
[`measure-2026-09-29-failure-4001`](https://github.com/haraldschilly/panobbgo/releases/tag/measure-2026-09-29-failure-4001).
In these files `RoundRobin_TRQ` is the arm **without** its failure handling.

* `summary.md`, `plan.json`: the main run; `summary-free.md`, `plan-free.json`: the supplement.
* `tables.md`: `_aware` and `_fa` against `RoundRobin_TRQ` per family (made by `family_table.py`).

Reproduce: unpack a tarball into `D`, then
`uv run python scripts/measure.py aggregate D --plan D/measure-summary/plan.json --out-dir out`.
