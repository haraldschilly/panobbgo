#!/usr/bin/env python
# -*- coding: utf8 -*-
# Copyright 2012-2026 Harald Schilly <harald.schilly@gmail.com>
"""Expensive-track measurement: panobbgo against the incumbents with q parallel workers.

The engine behind ``.github/workflows/measure.yml`` (roadmap
``planning/DESIGN_roadmap_2026-09-26.md`` §5.2; ``doc/dev/benchmarking.md``,
"Expensive-track measurement").  It runs the family track at small budgets
(``bm``·d evaluations, ``bm`` in {20, 100}) on the virtual clock (async
policy, log-normal durations, sigma 0.5, common random numbers per cell) with
q simulated workers, and scores AOCC over evaluations and ``aocc_time`` over
virtual time.  Subcommands:

``plan``
    Print the job matrix (JSON).  Stdlib only, so the planning job needs no
    dependencies::

        python scripts/measure.py plan --seeds 5
        python scripts/measure.py plan --seeds 1 --dims 2 --qs 1,4 \\
            --extra-units 'SMAC.free.b20.q1.d10.s42.i0;qLogEI.free.b100.q64.d5.s42.f0'

``run``
    Run the units of one shard and write one result file per unit (atomically,
    as each unit finishes, so a cut job keeps what it finished) plus
    ``meta_<shard>.json`` with the host's CPU::

        uv run python scripts/measure.py run --units core.free.b20.q4.d2.s42 --shard core-01 --out-dir out

``aggregate``
    Turn downloaded shard artifacts into ``summary.md`` / ``summary.json``
    (:func:`aggregate` says what is in them)::

        gh run download RUN_ID --pattern 'measure-*' --dir measure-raw
        uv run python scripts/measure.py aggregate measure-raw --plan plan.json --out-dir measure-summary

A **unit** is one strategy group on one cell and one base seed,
``<group>.<preset>[-<battery>].b<bm>.q<q>.d<dim>.s<seed>[.i<j>][.f<k>]``: every instance
of the preset at that dimension, with ``.i<j>`` only instance ``j`` of every
family, with ``.f<k>`` only the ``k``-th family (``plan`` splits a unit that
would not fit a shard that way, by instance first).  ``-<battery>``: the
battery seed the instances are drawn with (``plan --battery-seed``), only
when it is not :data:`DEFAULT_BATTERY_SEED`, so every id and result file of
the default battery is spelled as before.  The base seed moves the
optimisers' and the durations' streams, the battery seed the problems (a
fresh battery: new optima, rotations, failure regions); every group of a
run sees the same instances and the same streams, so the pairing across
groups holds on any battery, and cells on different batteries are kept
apart in the aggregate.  The groups:

``core``
    The panobbgo specs (``make_ioh_strategies``), the cheap-track external
    baselines (pycma IPOP/BIPOP, NGOpt, Optuna CmaEs/TPE) and Py-BOBYQA, the
    local reference.  All of them run in one process.
``qLogEI``, ``TuRBO1``, ``SMAC``
    The GP-based baselines, each in shards of its own (they cost minutes per
    run).  SMAC has no batch acquisition and runs at q = 1 only; qLogEI and
    SMAC are left out where a run would take hours (:func:`covered`).
``trq`` (opt-in: not in ``--groups all``)
    The **opt-in candidates** group (named ``trq`` for history; :data:`TRQ_SPECS`):
    the trust-region specs of DISCOVERY §66/§69.5
    (``harness_ioh.make_trust_region_strategies``: ``RoundRobin_TRQ``,
    ``Blocks_warm_CMAES_JSO_TRQ``, ``RoundRobin_COBYQA``,
    ``RoundRobin_TRQ_r05``, and §71's failure-region candidate
    ``RoundRobin_TRQ_fa``), on every cell like
    core, in shards of their own.  (The group also ran
    ``Blocks_warm_CMAES_JSO_dimbudget``, §72's dim/budget gate, until
    DISCOVERY §73 and ``RoundRobin_TRQ_aware``, §71's failure handling, until
    §77; both are defaults now, see :data:`RETIRED_SPECS`.)  Secondary panobbgo specs in the aggregate: not in the
    pool, not the headline; each gets a paired delta against the headline
    spec (:func:`summarize`, ``vs_headline``) and, when it shares another
    spec's RNG streams (``seed_name``), against that base spec
    (``vs_base``).  Pair them with the other
    groups in one run (``--groups core,qLogEI,TuRBO1,SMAC,trq``), or aggregate a ``trq`` run
    together with a run of the other groups on the same seeds.

Cost model: :data:`RUNNER_SECONDS`, measured on the runners (the ``trq`` row: a laptop
estimate, :data:`TRQ_LAPTOP_SECONDS` + :data:`CANDIDATE_LAPTOP_SECONDS` +
:data:`FAILURE_CANDIDATE_LAPTOP_SECONDS`); ``plan`` refuses
a plan with a shard estimated above :data:`TARGET_MINUTES`.

Parallelism: q ∈ ``--qs`` with ``q <= bm`` (at least ``dim`` full rounds of q
calls), so q = 64 runs at 100·d only.  Seeds: the first N of the decision
roster.  Battery: :data:`DEFAULT_BATTERY_SEED` unless ``--battery-seed``.
Every run is seeded and deterministic on one host, with no wall-clock limit (the GP baselines are exempt from it anyway).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

from rebaseline import resolve_seeds  # noqa: E402  (stdlib only, like this module's plan)

#: The cheap-track external baselines of the core group (the ``baselines`` extra).
CHEAP_EXTERNALS: Tuple[str, ...] = (
    "Baseline_pycma_IPOP",
    "Baseline_pycma_BIPOP",
    "Baseline_NGOpt",
    "Baseline_Optuna_CmaEs",
    "Baseline_Optuna_TPE",
)

#: The local model-based reference; cheap (under a few seconds a run), so it
#: runs with the core group, in the same process as the panobbgo specs.
LOCAL_REFERENCE = "Baseline_PyBOBYQA"

#: The trust-region candidates of the ``trq`` group (``harness_ioh.TRUST_REGION_NAMES``:
#: DISCOVERY §66, §69.5's start radius ``RoundRobin_TRQ_r05``, and §71's failure-region
#: candidate ``RoundRobin_TRQ_fa`` = ``failure_aware`` + the ``FailureModel`` filter).
#: Spelled out here: ``plan`` imports no panobbgo; a test pins the two equal.
TRUST_REGION_SPECS: Tuple[str, ...] = (
    "RoundRobin_TRQ",
    "Blocks_warm_CMAES_JSO_TRQ",
    "RoundRobin_COBYQA",
    "RoundRobin_TRQ_r05",
    "RoundRobin_TRQ_fa",
)

#: The specs of the ``trq`` group, the **opt-in candidates** awaiting a fresh-seed
#: confirmation (the name is historical: it began as the §66 trust-region group).
TRQ_SPECS: Tuple[str, ...] = TRUST_REGION_SPECS

#: Specs the groups ran once and no longer do, so that their old unit files still
#: aggregate as they did: name -> (group, RNG identity).  ``Blocks_warm_CMAES_JSO_dimbudget``
#: (``trq``, on the headline spec's streams) was §72's opt-in dim/budget gate; since
#: DISCOVERY §73 the gate is the headline spec's default, and the variant is gone from
#: the registries.  Its files in runs 36418128133 / 36418132989 predate the per-unit
#: ``rng_identity``, so :func:`base_specs` falls back to this map; runs dispatched later but
#: before §73 (the failure-preset runs 36535041375 / 36535045456 at c43c199) record it, and
#: need the map only for the group and the planned seeds.
#:
#: ``RoundRobin_TRQ_aware`` (``trq``, on ``RoundRobin_TRQ``'s streams) was §71's failure
#: handling of the trust-region arm; since DISCOVERY §77 it is the arm's default.  So in the
#: files of those two runs ``RoundRobin_TRQ`` is the arm *without* the handling, and
#: ``RoundRobin_TRQ_aware`` is what ``RoundRobin_TRQ`` is now.
RETIRED_SPECS: Dict[str, Tuple[str, str]] = {
    "Blocks_warm_CMAES_JSO_dimbudget": ("trq", "Blocks_warm_CMAES_JSO"),
    "RoundRobin_TRQ_aware": ("trq", "RoundRobin_TRQ"),
}

#: Group -> the external baselines it runs (``core``: the panobbgo specs too,
#: resolved at run time from ``make_ioh_strategies``; ``trq``: no external,
#: only :data:`TRQ_SPECS`).
GROUPS: Dict[str, Tuple[str, ...]] = {
    "core": CHEAP_EXTERNALS + (LOCAL_REFERENCE,),
    "qLogEI": ("Baseline_BoTorch_qLogEI",),
    "TuRBO1": ("Baseline_TuRBO1",),
    "SMAC": ("Baseline_SMAC_BB",),
    "trq": (),
}

#: The GP groups (shards of their own).
BO_GROUPS: Tuple[str, ...] = ("qLogEI", "TuRBO1", "SMAC")

#: The groups that run panobbgo specs: they run on every cell and are packed
#: to :data:`CORE_TARGET_MINUTES`.
PANOBBGO_GROUPS: Tuple[str, ...] = ("core", "trq")

#: ``--groups all``: the measurement of record (core and the GP baselines).
#: ``trq`` is opt-in, so the default grid and its cost do not change; a
#: confirmation run names it (``--groups core,qLogEI,TuRBO1,SMAC,trq``).
DEFAULT_GROUPS: Tuple[str, ...] = ("core",) + BO_GROUPS

#: Opt-in panobbgo specs per group, beyond ``make_ioh_strategies`` (core's).
GROUP_SPECS: Dict[str, Tuple[str, ...]] = {"trq": TRQ_SPECS}

#: The pre-declared headline panobbgo spec (the sharing portfolio accepted at
#: low budget); every other panobbgo spec is secondary.
HEADLINE_SPEC = "Blocks_warm_CMAES_JSO"

#: Labels in the tables: what a reader must know about a baseline's row.
LABELS: Dict[str, str] = {
    "Baseline_PyBOBYQA": "PyBOBYQA (sequential)",
    "Baseline_SMAC_BB": "SMAC_BB (q=1 only)",
}

#: Presets of the family track this measurement knows, with their dimensions.
PRESET_DIMS: Dict[str, Tuple[int, ...]] = {"free": (2, 5, 10), "failure": (2, 5), "wide": (2, 5, 10)}

#: Instances per (family, dim) of every preset (the preset default), and the
#: families per preset: the number of runs of a unit is their product.  ``wide``
#: (opt-in, ``harness_families.make_wide_battery``, DISCOVERY §68): 15 families,
#: so a unit is 3x a free unit; the default stays ``free``.
N_INSTANCES = 3
PRESET_FAMILIES: Dict[str, int] = {"free": 5, "failure": 4, "wide": 15}

#: The battery seed of every preset unless a unit names another
#: (``harness_families.DEFAULT_BATTERY_SEED``; spelled out here because
#: ``plan`` imports no panobbgo, and a test pins the two equal).  The
#: battery seed draws the problems (every instance's optimum, rotation,
#: failure region, ...); the base seed ``s<seed>`` only the optimisers' and
#: the durations' streams.  A unit on another battery carries it in its id
#: (:attr:`Unit.preset_token`): ``failure-20260928``.
DEFAULT_BATTERY_SEED = 20260910


def preset_token(preset: str, battery: int) -> str:
    """``preset`` on the default battery, else ``<preset>-<battery seed>`` (a unit id's and a cell's preset part)."""
    return preset if battery == DEFAULT_BATTERY_SEED else f"{preset}-{battery}"


def parse_preset_token(token: str) -> Tuple[str, int]:
    """The inverse of :func:`preset_token`: ``(preset, battery seed)``; canonical spellings only."""
    preset, sep, tail = token.partition("-")
    if not sep:
        return preset, DEFAULT_BATTERY_SEED
    if not tail.isdigit() or str(int(tail)) != tail or int(tail) == DEFAULT_BATTERY_SEED:
        # One spelling per battery: the default battery is the bare preset, no leading zeros.
        raise ValueError(f"not a canonical preset token: {token!r}")
    return preset, int(tail)


def check_battery_seed(battery: int) -> int:
    """``battery`` if it is a non-negative int.

    The sealed test set's battery seed is refused by the library when a unit
    runs (``lib.families.make_family_instances``); it is not spelled out
    here, since the sealed ids appear in ``panobbgo/sealed.py`` only.
    """
    if battery < 0:
        raise ValueError(f"battery seed {battery} is negative")
    return battery


#: The virtual clock of every run: async policy, log-normal durations.
DURATION = "lognormal"
SIGMA = 0.5


#: Laptop seconds of one run of the ``trq`` group's first three specs (``RoundRobin_TRQ``,
#: ``Blocks_warm_CMAES_JSO_TRQ``, ``RoundRobin_COBYQA`` on one instance, summed),
#: per ``(dim, budget, q)``: the 90th percentile over the 15 runs (5 families x 3 instances,
#: seed 42) of each cell of the free grid, measured locally on 2026-09-27 (Intel Core Ultra 7
#: 356H, 4 processes, niced; ``measure.py run`` of the 21 units ``trq.free.b*.q*.d*.s42``).
#: The whole grid took 3 minutes; COBYQA's subprocess bridge is most of a small cell's time.
#: No runner has run the group yet: :data:`RUNNER_SECONDS` scales these by
#: :data:`TRQ_RUNNER_FACTOR`.  Recalibrate from the first runner run's ``s/run`` (p90).
TRQ_LAPTOP_SECONDS: Dict[Tuple[int, int, int], float] = {
    (2, 40, 1): 1.09, (2, 40, 4): 0.80, (2, 40, 16): 0.86,
    (2, 200, 1): 1.28, (2, 200, 4): 1.45, (2, 200, 16): 2.12, (2, 200, 64): 1.51,
    (5, 100, 1): 0.89, (5, 100, 4): 0.95, (5, 100, 16): 0.94,
    (5, 500, 1): 2.72, (5, 500, 4): 2.49, (5, 500, 16): 2.89, (5, 500, 64): 2.92,
    (10, 200, 1): 1.18, (10, 200, 4): 1.26, (10, 200, 16): 1.23,
    (10, 1000, 1): 5.94, (10, 1000, 4): 5.17, (10, 1000, 16): 8.00, (10, 1000, 64): 4.57,
}  # fmt: skip

#: Laptop seconds of one run of the two candidates added later, ``RoundRobin_TRQ_r05`` and
#: ``Blocks_warm_CMAES_JSO_dimbudget`` (on one instance, summed), measured the same way on
#: 2026-09-28 (the 21 units ``trq.free.b*.q*.d*.s42`` with all five specs, 4 processes,
#: ``nice -n 10 ionice -c3``; the p90 over the cell's 15 runs; the whole grid took 4 minutes).
#: ``RoundRobin_TRQ_r05`` is most of it (up to 2.5 s at d = 10, 100·d), the gated Blocks
#: variant at most 0.5 s.  The three first specs, re-measured in that run next to the two,
#: came out at 0.7-1.5x :data:`TRQ_LAPTOP_SECONDS` per cell (a one-seed p90 is noisy, and
#: five specs now share the four processes); the table is kept, the generous
#: :data:`TRQ_RUNNER_FACTOR` covers the spread.  The gated variant left the group with
#: DISCOVERY §73 (the gate is the headline default); its share is kept in the table, a small
#: overestimate.
CANDIDATE_LAPTOP_SECONDS: Dict[Tuple[int, int, int], float] = {
    (2, 40, 1): 0.08, (2, 40, 4): 0.07, (2, 40, 16): 0.09,
    (2, 200, 1): 0.24, (2, 200, 4): 0.51, (2, 200, 16): 0.91, (2, 200, 64): 0.69,
    (5, 100, 1): 0.15, (5, 100, 4): 0.17, (5, 100, 16): 0.18,
    (5, 500, 1): 0.95, (5, 500, 4): 1.38, (5, 500, 16): 1.59, (5, 500, 64): 1.14,
    (10, 200, 1): 0.41, (10, 200, 4): 0.31, (10, 200, 16): 0.29,
    (10, 1000, 1): 2.72, (10, 1000, 4): 2.37, (10, 1000, 16): 2.74, (10, 1000, 64): 1.97,
}  # fmt: skip

#: Laptop seconds of one run of §71's failure-region candidates, ``RoundRobin_TRQ_fa`` and
#: ``RoundRobin_TRQ_aware`` (on one instance, summed), measured 2026-09-28 like
#: :data:`CANDIDATE_LAPTOP_SECONDS` (seed 42, 4 processes, ``nice -n 10 ionice -c3``, the p90 per
#: cell) on both the free grid (15 runs a cell) and the failure grid (d 2/5, 12 runs a cell); each
#: entry is the larger of the two presets.  The failure preset is the dearer one where it binds
#: (d2/200/q1 3.5 s against 0.5 s free: the model's queries and the filter); d = 10 is free only.
#: (2, 40, 1) is the first cell of the run, process start-up included (the failure preset's
#: 0.11 s is the steady value); kept, it only rounds the estimate up.  ``_aware`` left the group
#: with DISCOVERY §77; its share is kept, a small overestimate.  The other trq specs'
#: tables are free-grid measurements only (the failure preset is not measured for them).
FAILURE_CANDIDATE_LAPTOP_SECONDS: Dict[Tuple[int, int, int], float] = {
    (2, 40, 1): 1.15, (2, 40, 4): 0.11, (2, 40, 16): 0.10,
    (2, 200, 1): 3.47, (2, 200, 4): 0.62, (2, 200, 16): 1.25, (2, 200, 64): 1.34,
    (5, 100, 1): 0.25, (5, 100, 4): 0.26, (5, 100, 16): 0.31,
    (5, 500, 1): 1.79, (5, 500, 4): 2.56, (5, 500, 16): 2.71, (5, 500, 64): 3.38,
    (10, 200, 1): 0.43, (10, 200, 4): 0.43, (10, 200, 16): 0.41,
    (10, 1000, 1): 2.94, (10, 1000, 4): 3.31, (10, 1000, 16): 10.1, (10, 1000, 64): 4.77,
}  # fmt: skip

#: Runner / laptop time of the same run, for the ``trq`` estimate: the top of the 2-4x the
#: runners took over the laptop on the cells measured on both (the SMAC note below).  A
#: generous factor costs little here: a trq unit is estimated at under 3 minutes.
TRQ_RUNNER_FACTOR = 4.0

#: Runner seconds of ONE run, per group and ``(dim, budget = bm*dim, q)``: the 90th
#: percentile over the 75 runs (5 seeds x 5 families x 3 instances) of each cell of
#: measure.yml run 36274781342 (2026-09-26, free preset, 4 processes on a 4-core runner,
#: one BLAS thread each; most runners an AMD EPYC 7763, the slowest class seen), plus
#: the two calibration units of smoke run 36268659424 (qLogEI d = 5, 100·d, q = 16 / 64).
#: A GP group's "run" is one strategy on one instance; the core group's is all its specs
#: on one instance (the p90 of their summed seconds).  The run's elapsed time includes
#: the contention of four concurrent runs, as in a shard.  With :func:`unit_minutes`
#: the table over-estimates the measured unit walls of that run by 1.56x in total and
#: under-estimates none of them.  Rows not measured on a runner (they only decide
#: coverage) are marked; every other cell extrapolates (:func:`run_seconds`).
#: The ``s/run`` columns of a run's summary recalibrate it (``doc/dev/benchmarking.md``).  The ``trq`` row
#: is not measured on a runner: an estimate
#: ((:data:`TRQ_LAPTOP_SECONDS` + :data:`CANDIDATE_LAPTOP_SECONDS` +
#: :data:`FAILURE_CANDIDATE_LAPTOP_SECONDS`) x :data:`TRQ_RUNNER_FACTOR`).
RUNNER_SECONDS: Dict[str, Dict[Tuple[int, int, int], float]] = {
    "core": {
        (2, 40, 1): 1, (2, 40, 4): 2, (2, 40, 16): 1,
        (2, 200, 1): 6, (2, 200, 4): 6, (2, 200, 16): 5, (2, 200, 64): 3,
        (5, 100, 1): 2, (5, 100, 4): 4, (5, 100, 16): 4,
        (5, 500, 1): 20, (5, 500, 4): 20, (5, 500, 16): 21, (5, 500, 64): 14,
        (10, 200, 1): 7, (10, 200, 4): 8, (10, 200, 16): 8,
        (10, 1000, 1): 34, (10, 1000, 4): 27, (10, 1000, 16): 27, (10, 1000, 64): 52,
    },
    "qLogEI": {
        (2, 40, 1): 28, (2, 40, 4): 45, (2, 40, 16): 51,
        (2, 200, 1): 334, (2, 200, 4): 325, (2, 200, 16): 477, (2, 200, 64): 1003,
        (5, 100, 1): 194, (5, 100, 4): 252, (5, 100, 16): 284,
        (5, 500, 1): 2527, (5, 500, 4): 2916, (5, 500, 16): 3089, (5, 500, 64): 4330,
        (10, 200, 1): 695, (10, 200, 4): 831, (10, 200, 16): 819,
    },
    "TuRBO1": {
        (2, 40, 1): 19, (2, 40, 4): 6, (2, 40, 16): 2,
        (2, 200, 1): 136, (2, 200, 4): 29, (2, 200, 16): 13, (2, 200, 64): 4,
        (5, 100, 1): 39, (5, 100, 4): 11, (5, 100, 16): 4,
        (5, 500, 1): 275, (5, 500, 4): 78, (5, 500, 16): 32, (5, 500, 64): 10,
        (10, 200, 1): 137, (10, 200, 4): 26, (10, 200, 16): 8,
        (10, 1000, 1): 862, (10, 1000, 4): 334, (10, 1000, 16): 174, (10, 1000, 64): 99,
    },
    "SMAC": {
        (2, 40, 1): 42, (2, 200, 1): 188, (5, 100, 1): 106, (10, 200, 1): 1391,
        # Not measured on a runner: on the laptop a run was stopped unfinished after
        # 40 min; the runner took 2-4x the laptop's time on the cells measured on both.
        (5, 500, 1): 2400 * 2.5,
    },
    # An ESTIMATE, not measured on a runner: the laptop p90s of all seven specs x TRQ_RUNNER_FACTOR.
    "trq": {
        k: math.ceil((v + CANDIDATE_LAPTOP_SECONDS[k] + FAILURE_CANDIDATE_LAPTOP_SECONDS[k]) * TRQ_RUNNER_FACTOR)
        for k, v in TRQ_LAPTOP_SECONDS.items()
    },
}  # fmt: skip

#: Fixed seconds per unit on top of its runs (process pool, imports, instance set-up):
#: without it the smallest units, a few seconds of runs each, are under-estimated.
UNIT_OVERHEAD_SECONDS = 30.0

#: A GP baseline runs on a cell only if one run at q = 1 is estimated at most this
#: long on a runner (an hour).  With :data:`RUNNER_SECONDS` that is the coverage the
#: laptop-based estimate set before (no qLogEI or SMAC at d = 10, 100·d; no SMAC at
#: d = 5, 100·d); a recalibration must not move it unnoticed (the tests pin it).
#: Coverage does not depend on q (SMAC aside), so the pool of baselines is the same
#: in every q cell of a (preset, dim, budget).
MAX_RUN_SECONDS = 3600.0

#: Growth of a run's time with the budget at a fixed dimension, for cells outside the
#: table (the runner data: 1.5-1.6 for qLogEI, 1.2 for TuRBO, 0.9-1.0 for SMAC over 5x).
BUDGET_EXPONENT = 1.6

#: Wall-minute target of a shard (``plan --target-minutes``): ``plan`` refuses a plan
#: with a shard estimated above it.
TARGET_MINUTES = 90.0

#: The step limit of a shard (``measure.yml``; the job's limit is 10 minutes above it,
#: for the set-up and the upload).  Well above the target: the estimate is a p90, and a
#: one-round unit waits for its slowest run.
STEP_LIMIT_MINUTES = 140.0


def run_seconds(group: str, dim: int, budget: int, q: int) -> float:
    """Estimated runner seconds of one run of ``group`` (the core group: all its specs on one instance).

    The entry of :data:`RUNNER_SECONDS`; else, at the same (or the nearest
    larger) dimension, the entry with the nearest budget, then the nearest q
    (on a log scale; a tie goes to the larger, the dearer for qLogEI), scaled
    by ``(budget / b) ** BUDGET_EXPONENT``.  Sizes the shards and decides
    coverage only: it never changes a number.
    """
    table = RUNNER_SECONDS[group]
    if (dim, budget, q) in table:
        return float(table[(dim, budget, q)])
    dims = sorted({d for d, _, _ in table})
    ref_dim = next((d for d in dims if d >= dim), dims[-1])
    ref_b = min({b for d, b, _ in table if d == ref_dim}, key=lambda b: abs(math.log(b / budget)))
    ref_q = min(
        sorted({x for d, b, x in table if (d, b) == (ref_dim, ref_b)}, reverse=True),
        key=lambda x: abs(math.log(x / q)),
    )
    return float(table[(ref_dim, ref_b, ref_q)]) * (budget / ref_b) ** BUDGET_EXPONENT


def covered(group: str, bm: int, dim: int, q: int) -> bool:
    """Whether ``group`` runs on the cell ``(bm, dim, q)``.

    The core and ``trq`` groups run everywhere.  A GP baseline runs where one run *at
    q = 1* is estimated at most :data:`MAX_RUN_SECONDS`: everything but
    d = 10 at 100·d for qLogEI (about 2.5 h a run) and SMAC, and SMAC at
    d = 5, 100·d (over 40 min a run on the laptop).  SMAC has no batch
    acquisition, so it runs at q = 1 only (the guide reports it there).
    """
    if group in PANOBBGO_GROUPS:
        return True
    if group not in RUNNER_SECONDS:
        raise ValueError(f"unknown group {group!r}")
    if group == "SMAC" and q != 1:
        return False
    return run_seconds(group, dim, bm * dim, 1) <= MAX_RUN_SECONDS


# ---------------------------------------------------------------------------
# units and the plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True, order=True)
class Unit:
    """One strategy group on one cell (preset, budget multiplier, q, dim), one base seed, and instances.

    ``inst = -1``: every instance; ``inst = j``: instance ``j`` of every
    family.  ``fam = -1``: every family; ``fam = k``: only the ``k``-th family
    of the preset (battery order).  Both set: one run per strategy.
    ``battery``: the battery seed the preset's instances are drawn with
    (:data:`DEFAULT_BATTERY_SEED` unless the id's preset part names another,
    ``failure-20260928``).
    """

    group: str
    preset: str
    bm: int
    q: int
    dim: int
    seed: int
    inst: int = -1
    fam: int = -1
    battery: int = DEFAULT_BATTERY_SEED

    @property
    def preset_token(self) -> str:
        """The preset part of the id: ``<preset>`` on the default battery, else ``<preset>-<battery seed>``."""
        return preset_token(self.preset, self.battery)

    @property
    def id(self) -> str:
        """``<group>.<preset>[-<battery>].b<bm>.q<q>.d<dim>.s<seed>[.i<j>][.f<k>]`` (also the result file's stem)."""
        tail = (f".i{self.inst}" if self.inst >= 0 else "") + (f".f{self.fam}" if self.fam >= 0 else "")
        return f"{self.group}.{self.preset_token}.b{self.bm}.q{self.q}.d{self.dim}.s{self.seed}{tail}"

    @classmethod
    def parse(cls, text: str) -> "Unit":
        """The inverse of :attr:`id`: only canonical ids (``parse(t).id == t``; no ``.i-1``, ``.i01``)."""
        try:
            parts = text.strip().split(".")
            if len(parts) not in (6, 7, 8):
                raise ValueError
            group, token, b, q, d, s = parts[:6]
            preset, battery = parse_preset_token(token)
            if not (b[0] == "b" and q[0] == "q" and d[0] == "d" and s[0] == "s"):
                raise ValueError
            inst = fam = -1
            tail = parts[6:]
            if tail and tail[0][0] == "i":
                inst = int(tail.pop(0)[1:])
            if tail and tail[0][0] == "f":
                fam = int(tail.pop(0)[1:])
            if tail:
                raise ValueError
            unit = cls(group, preset, int(b[1:]), int(q[1:]), int(d[1:]), int(s[1:]), inst, fam, battery)
            check_battery_seed(unit.battery)
        except (ValueError, IndexError):
            raise ValueError(
                f"not a unit id: {text!r} (want <group>.<preset>[-<battery>].b<bm>.q<q>.d<dim>.s<seed>[.i<j>][.f<k>])"
            ) from None
        if unit.group not in GROUPS or unit.preset not in PRESET_DIMS:
            raise ValueError(f"unknown group or preset in {text!r}")
        if not (-1 <= unit.inst < N_INSTANCES):
            raise ValueError(f"instance out of range in {text!r}")
        if not (-1 <= unit.fam < PRESET_FAMILIES[unit.preset]):
            raise ValueError(f"family out of range in {text!r}")
        if unit.id != text.strip():
            # One spelling per unit: result files, the plan and missing_units match ids as strings.
            raise ValueError(f"not a canonical unit id: {text!r} (the canonical spelling is {unit.id!r})")
        return unit

    @property
    def n_runs(self) -> int:
        """Problem instances of the unit (every group runs each of them once per strategy)."""
        return (PRESET_FAMILIES[self.preset] if self.fam < 0 else 1) * (N_INSTANCES if self.inst < 0 else 1)

    def split(self) -> List["Unit"]:
        """One unit per instance index (a unit already split by instance stays as it is)."""
        return [self] if self.inst >= 0 else [replace(self, inst=j) for j in range(N_INSTANCES)]

    def split_families(self) -> List["Unit"]:
        """One unit per family (a unit already split by family stays as it is)."""
        return [self] if self.fam >= 0 else [replace(self, fam=k) for k in range(PRESET_FAMILIES[self.preset])]


def int_list(spec: str) -> List[int]:
    """``"1,4,16"`` -> ``[1, 4, 16]``."""
    return [int(x) for x in spec.replace(" ", "").split(",") if x]


def make_units(
    seeds: Sequence[int],
    presets: Sequence[str],
    bms: Sequence[int],
    dims: Optional[Sequence[int]],
    qs: Sequence[int],
    groups: Sequence[str],
    battery: int = DEFAULT_BATTERY_SEED,
) -> List[Unit]:
    """Every unit of the grid that :func:`covered` admits, with ``q <= bm``, on battery seed ``battery``."""
    check_battery_seed(battery)
    units = []
    for preset in presets:
        if preset not in PRESET_DIMS:
            raise ValueError(f"unknown preset {preset!r}; known: {', '.join(PRESET_DIMS)}")
        pdims = [d for d in PRESET_DIMS[preset] if dims is None or d in dims]
        for group in groups:
            if group not in GROUPS:
                raise ValueError(f"unknown group {group!r}; known: {', '.join(GROUPS)}")
            for bm in bms:
                for q in qs:
                    if q > bm:
                        continue
                    for dim in pdims:
                        if not covered(group, bm, dim, q):
                            continue
                        units.extend(Unit(group, preset, bm, q, dim, s, battery=battery) for s in seeds)
    return units


def unit_minutes(unit: Unit, jobs: int) -> float:
    """Estimated wall minutes of a unit: its runs spread over ``jobs`` processes, in rounds, plus the overhead."""
    per_run = run_seconds(unit.group, unit.dim, unit.bm * unit.dim, unit.q)
    return (math.ceil(unit.n_runs / jobs) * per_run + UNIT_OVERHEAD_SECONDS) / 60.0


def fits(minutes: float, target_minutes: float) -> bool:
    """Whether an estimate fits the target, as the plan reports it (``est_min``: whole minutes, rounded up)."""
    return math.ceil(minutes) <= target_minutes


def split_to_fit(unit: Unit, jobs: int, target_minutes: float) -> List[Unit]:
    """``unit`` itself if it fits ``target_minutes``, else the first split whose parts all fit.

    By instance first (``.i<j>``), then by family (``.f<k>``: all instances of
    one family, one round on a 4-core runner where an instance's five
    families take two), then both (one run each).  When not even single runs
    fit, the single runs: :func:`cmd_plan` then refuses the plan.
    """
    if fits(unit_minutes(unit, jobs), target_minutes):
        return [unit]
    by_both = [p for part in unit.split() for p in part.split_families()]
    for parts in (unit.split(), unit.split_families()):
        if all(fits(unit_minutes(p, jobs), target_minutes) for p in parts):
            return parts
    return by_both


def split_long(units: Sequence[Unit], jobs: int, target_minutes: float) -> List[Unit]:
    """Split every unit estimated above ``target_minutes`` (:func:`split_to_fit`)."""
    return [p for u in units for p in split_to_fit(u, jobs, target_minutes)]


def pack(units: Sequence[Unit], jobs: int, target_minutes: float) -> List[List[Unit]]:
    """Pack the units of one group into shards of about ``target_minutes`` wall time on ``jobs`` cores.

    First-fit decreasing on :func:`unit_minutes`; a unit longer than the
    target gets a shard of its own.  A shard's load is :func:`shard_minutes`
    and the test :func:`fits`, exactly as :func:`_entry` and
    :func:`plan_problems` see it.
    """
    bins: List[List[Unit]] = []
    for u in sorted(units, key=lambda u: (-unit_minutes(u, jobs), u)):
        for items in bins:
            if fits(shard_minutes(items + [u], jobs), target_minutes):
                items.append(u)
                break
        else:
            bins.append([u])
    return [sorted(items) for items in bins]


def shard_minutes(units: Sequence[Unit], jobs: int) -> float:
    """Estimated wall minutes of a shard: its units one after the other (``fsum``: independent of the order)."""
    return math.fsum(unit_minutes(u, jobs) for u in units)


#: Wall-minute target of a core shard: smaller than the GP shards', so the
#: panobbgo side (every paired comparison's one side) is spread over a few jobs.
CORE_TARGET_MINUTES = 30.0


def _entry(shard: str, group: str, items: Sequence[Unit], jobs: int, calibration: bool = False) -> Dict[str, Any]:
    return {
        "shard": shard,
        "group": group,
        "units": ";".join(u.id for u in items),
        "n_units": len(items),
        "est_min": int(math.ceil(shard_minutes(items, jobs))),
        # Calibration units (``--extra-units``) are timed and reported apart, never analysed with the grid.
        "calibration": calibration,
    }


def runs_of(unit: Unit) -> Set[Unit]:
    """The single runs (one instance of one family) a unit covers, as units with ``inst`` and ``fam`` set."""
    return {p for part in unit.split() for p in part.split_families()}


def _compact(unit: Unit, left: Sequence[Unit]) -> List[Unit]:
    """``left`` (single runs of ``unit``) as few units as possible: whole instances where they are complete."""
    if set(left) == runs_of(unit):
        return [unit]
    out: List[Unit] = []
    for part in unit.split():
        mine = runs_of(part)
        have = [r for r in left if r in mine]
        out.extend([part] if len(have) == len(mine) else sorted(have))
    return out


def uncovered(extra: Sequence[Unit], grid: Iterable[Unit]) -> List[Unit]:
    """The parts of ``extra`` the grid does not run already, as smaller units where needed.

    An extra unit wholly covered by the grid is dropped; one partly covered
    keeps its uncovered runs (whole instances where it can); duplicates among
    the extras collapse.
    """
    have: Set[Unit] = set()
    for u in grid:
        have |= runs_of(u)
    out: List[Unit] = []
    for u in extra:
        parts = runs_of(u)
        left = sorted(parts - have)
        if left:
            out.extend(_compact(u, left))
        have |= parts
    return out


def plan(units: Sequence[Unit], jobs: int, target_minutes: float, extra: Sequence[Unit] = ()) -> List[Dict[str, Any]]:
    """The matrix entries: one per shard, the core group first, then the ``extra`` shards.

    A unit estimated above the target is split first (:func:`split_to_fit`).
    ``extra`` units are calibration runs: only the runs the grid does not do
    already (:func:`uncovered`), so no run is measured twice, split and packed
    per group like the grid's, in shards ``extra-NN`` of their own, marked
    ``calibration``.
    """

    def shards(group: str, todo: Sequence[Unit]) -> List[List[Unit]]:
        target = min(target_minutes, CORE_TARGET_MINUTES) if group in PANOBBGO_GROUPS else target_minutes
        return pack(split_long(todo, jobs, target), jobs, target)

    entries = []
    for group in GROUPS:
        for i, items in enumerate(shards(group, [u for u in units if u.group == group]), 1):
            entries.append(_entry(f"{group}-{i:02d}", group, items, jobs))
    left = uncovered(extra, units)
    extra_shards = [(g, items) for g in GROUPS for items in shards(g, [u for u in left if u.group == g])]
    for i, (group, items) in enumerate(extra_shards, 1):
        entries.append(_entry(f"extra-{i:02d}", group, items, jobs, calibration=True))
    return entries


def plan_problems(entries: Sequence[Dict[str, Any]], target_minutes: float) -> List[str]:
    """Why a plan must not run: too many shards, or a shard estimated above the target (empty: fine)."""
    problems = []
    if target_minutes > STEP_LIMIT_MINUTES:
        problems.append(f"the target {target_minutes:g} min is above the step limit {STEP_LIMIT_MINUTES:g} min")
    if len(entries) > 256:
        problems.append(f"{len(entries)} shards; a GitHub matrix takes at most 256")
    # One line per unit of the grid (or extra), not per single run it was split into.
    over: Dict[str, List[Tuple[int, str]]] = {}
    for e in entries:
        if e["est_min"] > target_minutes:
            for text in e["units"].split(";"):
                base = replace(Unit.parse(text), inst=-1, fam=-1).id
                over.setdefault(base, []).append((e["est_min"], e["shard"]))
    for base, shards in over.items():
        longest, where = max(shards)
        names = sorted({s for _, s in shards})
        problems.append(
            f"{base}: {len(names)} shard(s) above the target {target_minutes:g} min, the longest {longest} min "
            f"({where}{f' and {len(names) - 1} more' if len(names) > 1 else ''}); not even single runs fit: "
            "raise --target-minutes or leave the cell out"
        )
    return problems


def _grid(args: argparse.Namespace) -> Tuple[List[Unit], List[Unit]]:
    """The grid units and the extra (calibration) units of ``plan`` / ``cost``'s arguments."""
    groups = (
        list(DEFAULT_GROUPS) if args.groups in ("", "all") else [g.strip() for g in args.groups.split(",") if g.strip()]
    )
    units = make_units(
        resolve_seeds(args.seeds),
        [p.strip() for p in args.presets.split(",") if p.strip()],
        int_list(args.budgets),
        int_list(args.dims) if args.dims else None,
        int_list(args.qs),
        groups,
        battery_seed(args.battery_seed),
    )
    extra = [Unit.parse(u) for u in (args.extra_units or "").split(";") if u.strip()]
    return units, extra


def battery_seed(text: Optional[str]) -> int:
    """The ``--battery-seed`` argument: empty for :data:`DEFAULT_BATTERY_SEED`, else a non-negative int."""
    text = (text or "").strip()
    if not text:
        return DEFAULT_BATTERY_SEED
    try:
        value = int(text)
    except ValueError:
        raise ValueError(f"--battery-seed: not an integer: {text!r}") from None
    return check_battery_seed(value)


def plan_cost(entries: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Per group of a plan: units, runs, shards, estimated runner-minutes and the longest shard.

    The same estimate :func:`plan` packs by (:func:`unit_minutes`: the
    :data:`RUNNER_SECONDS` p90 per run, in rounds over the runner's cores,
    plus the per-unit overhead), so a total leans high and is not a
    measurement.  Runner-minutes (the sum of the shards' estimates) are what
    a run bills; its wall time is about the longest shard when every shard
    gets a runner at once, and more when the account's concurrent-job limit
    queues them.  Calibration shards are a row of their own per group.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for e in entries:
        key = e["group"] + (" (extra)" if e["calibration"] else "")
        row = out.setdefault(key, {"units": 0, "runs": 0, "shards": 0, "runner_min": 0, "longest_min": 0})
        items = [Unit.parse(t) for t in e["units"].split(";")]
        row["units"] += len(items)
        row["runs"] += sum(u.n_runs for u in items)
        row["shards"] += 1
        row["runner_min"] += int(e["est_min"])
        row["longest_min"] = max(row["longest_min"], int(e["est_min"]))
    return out


def cmd_cost(args: argparse.Namespace) -> int:
    """Print the plan's estimated cost per group (markdown), and why ``plan`` would refuse it, if it would."""
    units, extra = _grid(args)
    if not units and not extra:
        print("error: the grid is empty", file=sys.stderr)
        return 2
    entries = plan(units, args.runner_cores, args.target_minutes, extra)
    rows = plan_cost(entries)
    print("| group | units (after splits) | runs | shards | runner-h (est.) | longest shard (min) |")
    print("|---|---|---|---|---|---|")
    for group, r in rows.items():
        hours = r["runner_min"] / 60
        print(f"| {group} | {r['units']} | {r['runs']} | {r['shards']} | {hours:.1f} | {r['longest_min']} |")
    total = sum(r["runner_min"] for r in rows.values()) / 60
    print(f"| total | | {sum(r['runs'] for r in rows.values())} | {len(entries)} | {total:.1f} | |")
    for p in plan_problems(entries, args.target_minutes):
        print(f"refused by plan: {p}")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    units, extra = _grid(args)
    if not units and not extra:
        print("error: the grid is empty", file=sys.stderr)
        return 2
    entries = plan(units, args.runner_cores, args.target_minutes, extra)
    problems = plan_problems(entries, args.target_minutes)
    if problems:
        # Refuse rather than warn: a shard over its estimate ran into the step limit once (run 36274781342).
        for p in problems:
            print(f"error: {p}", file=sys.stderr)
        return 2
    print(json.dumps({"include": entries}, separators=(",", ":")))
    return 0


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` through a temporary file and a rename: a reader never sees half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def host_info() -> Dict[str, Any]:
    """The CPU and FP-relevant environment of this host (recorded in every result file)."""
    info: Dict[str, Any] = {
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "runner": os.environ.get("RUNNER_NAME"),
        "env": {
            k: os.environ.get(k)
            for k in (
                "OPENBLAS_CORETYPE",
                "OPENBLAS_L2_SIZE",
                "NPY_DISABLE_CPU_FEATURES",
                "OPENBLAS_NUM_THREADS",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "ATEN_CPU_CAPABILITY",
                "MKL_CBWR",
                "MKL_ENABLE_INSTRUCTIONS",
                "ONEDNN_MAX_CPU_ISA",
            )
            if os.environ.get(k) is not None
        },
    }
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text()
        for line in cpuinfo.splitlines():
            if line.startswith("model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
                break
        flags = next((line.split(":", 1)[1].split() for line in cpuinfo.splitlines() if line.startswith("flags")), [])
        info["avx512f"] = "avx512f" in flags
        info["avx2"] = "avx2" in flags
    except OSError:
        info["cpu_model"] = platform.processor() or None
    try:
        info["lscpu"] = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        info["lscpu"] = None
    return info


def fp_class(host: Dict[str, Any]) -> str:
    """A short label of a host's FP class: CPU model and whether it has AVX-512."""
    return f"{host.get('cpu_model') or '?'}{' +avx512' if host.get('avx512f') else ''}"


def fp_label(payload: Dict[str, Any]) -> str:
    """The FP environment of a unit result: ``fp_env_id`` (#359) when recorded, else the CPU class."""
    fp_id = (payload.get("result") or {}).get("fp_env_id")
    return str(fp_id) if fp_id else fp_class(payload.get("host") or {})


def _strategies(group: str) -> List[Any]:
    from panobbgo.harness_baselines import make_baseline_strategies
    from panobbgo.harness_ioh import make_ioh_strategies, make_trust_region_strategies

    names = list(GROUPS[group])
    specs = list(make_ioh_strategies()) if group == "core" else []
    if group == "trq":
        # The opt-in candidates: the trust-region specs.
        specs = make_trust_region_strategies(TRUST_REGION_SPECS)
        if [s.name for s in specs] != list(TRQ_SPECS):
            raise ValueError(f"trq: the harness factories gave {[s.name for s in specs]}, want {TRQ_SPECS}")
    by_name = {s.name: s for s in make_baseline_strategies(names)}
    missing = [n for n in names if n not in by_name]
    if missing:
        raise ValueError(f"unknown baseline names {missing}")
    return specs + [by_name[n] for n in names]


def _instances(preset: str, dim: int, inst: int = -1, fam: int = -1, battery: int = DEFAULT_BATTERY_SEED) -> List[Any]:
    """The instances of ``preset`` at ``dim`` on battery seed ``battery`` (``inst`` / ``fam``: only those)."""
    from panobbgo.harness_families import make_failure_battery, make_families_battery, make_wide_battery

    make = {"free": make_families_battery, "failure": make_failure_battery, "wide": make_wide_battery}[preset]
    instances = list(make(dims=(dim,), n_instances=N_INSTANCES, seed=check_battery_seed(battery)))
    families = list(dict.fromkeys(str(p.family) for _, p in instances))  # battery order
    if len(families) != PRESET_FAMILIES[preset]:
        raise ValueError(f"preset {preset!r}: {len(families)} families, PRESET_FAMILIES says {PRESET_FAMILIES[preset]}")
    return [
        (n, p)
        for n, p in instances
        if (inst < 0 or int(p.instance) == inst) and (fam < 0 or str(p.family) == families[fam])
    ]


def run_unit(unit: Unit, jobs: int, progress: bool = False) -> Dict[str, Any]:
    """Run one unit and return its result (an ``IOHHarnessResult`` dict) with the unit's key."""
    from panobbgo.harness_families import run_family_harness
    from panobbgo.virtual_clock import VirtualSpec

    t0 = time.time()
    instances = _instances(unit.preset, unit.dim, unit.inst, unit.fam, unit.battery)
    if not instances:
        raise ValueError(f"{unit.id}: no instances")
    specs = _strategies(unit.group)
    result = run_family_harness(
        specs,
        instances,
        budget_multiplier=unit.bm,
        base_seed=unit.seed,
        sync_eval=True,
        progress=progress,
        battery_name=f"measure-{unit.preset_token}-b{unit.bm}",
        jobs=jobs,
        virtual=VirtualSpec(workers=unit.q, duration=DURATION, sigma=SIGMA, policy="async"),
    )
    return {
        "unit": unit.id,
        "group": unit.group,
        "preset": unit.preset,
        "bm": unit.bm,
        "q": unit.q,
        "dim": unit.dim,
        "seed": unit.seed,
        "inst": unit.inst,
        "fam": unit.fam,
        "battery_seed": unit.battery,
        "elapsed_s": time.time() - t0,
        # Each spec's RNG identity (``seed_name or name``): the aggregate pairs a variant with its base spec on it.
        "rng_identity": {s.name: s.rng_identity for s in specs},
        "result": result.to_dict(),
    }


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return os.environ.get("GITHUB_SHA", "unknown")


def cmd_run(args: argparse.Namespace) -> int:
    import panobbgo.fp_pin  # noqa: F401  # pyright: ignore[reportUnusedImport]  (the FP pin, before numpy loads)
    from panobbgo import local_run

    if not args.no_nice:
        local_run.be_nice()
    local_run.pin_blas_env()  # before torch loads: it reads OMP_NUM_THREADS once
    local_run.pin_blas()
    units = [Unit.parse(u) for u in args.units.split(";") if u.strip()]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = args.jobs or os.cpu_count() or 1
    host = host_info()
    meta: Dict[str, Any] = {
        "shard": args.shard,
        "units": [u.id for u in units],
        "done": [],
        "failed": [],
        "git_sha": _git_sha(),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "started": datetime.now(tz=timezone.utc).isoformat(),
        "jobs": jobs,
        "host": host,
        "calibration": args.calibration,
    }
    meta_path = out_dir / f"meta_{args.shard}.json"
    print(f"shard {args.shard}: {len(units)} unit(s) on {fp_class(host)}, {jobs} process(es)", flush=True)
    status = 0
    for i, unit in enumerate(units, 1):
        print(f"[{i}/{len(units)}] {unit.id}", flush=True)
        try:
            payload = run_unit(unit, jobs, progress=args.progress)
        except Exception as exc:  # noqa: BLE001 — record, go on with the next unit
            print(f"error: {unit.id}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            meta["failed"].append(unit.id)
            status = 1
        else:
            payload.update(shard=args.shard, host=host, git_sha=meta["git_sha"], calibration=args.calibration)
            write_atomic(out_dir / f"{unit.id}.json", json.dumps(payload, default=float))
            meta["done"].append(unit.id)
            print(f"    done in {payload['elapsed_s'] / 60:.1f} min", flush=True)
        # Rewritten after every unit: a job cut by its timeout still says what it finished.
        meta["finished"] = datetime.now(tz=timezone.utc).isoformat()
        meta["status"] = status
        write_atomic(meta_path, json.dumps(meta, indent=2))
    return status


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------

#: A cell of the summary: (preset token, dim, bm, q); the preset token
#: (:func:`preset_token`) carries the battery seed when it is not the
#: default, so runs on different batteries never share a cell or a pool.
Cell = Tuple[str, int, int, int]
#: A paired observation: (seed, family, instance).
Key = Tuple[int, str, int]

METRICS: Tuple[str, ...] = ("aocc", "aocc_time")


def headline_metric(q: int) -> str:
    """The pre-declared headline metric of a cell: ``aocc`` at q = 1, ``aocc_time`` at q > 1."""
    return "aocc" if q == 1 else "aocc_time"


@dataclass
class Obs:
    """One run's scores and where it ran."""

    aocc: float
    aocc_time: Optional[float]
    shard: str
    fp: str
    error: Optional[str]
    elapsed_s: float
    #: Ended by an exception (``IOHRunRecord.crashed``): scored 0 on both metrics.
    crashed: bool = False
    #: Cut by a wall-clock deadline (``IOHRunRecord.timed_out``): scored up to the cut.
    timed_out: bool = False

    @property
    def hard_error(self) -> bool:
        """A crash or a wall-clock timeout (``EndedEarly`` is a scored run that stopped itself, not an error)."""
        return self.crashed or self.timed_out


def label(name: str) -> str:
    """The table label of a strategy (``Baseline_`` dropped, :data:`LABELS` applied)."""
    return LABELS.get(name, name.removeprefix("Baseline_"))


def is_external(name: str) -> bool:
    """External baselines are the ``Baseline_*`` specs; the rest are panobbgo's."""
    return name.startswith("Baseline_")


def group_of(name: str) -> str:
    """The group a strategy runs in (a panobbgo spec: ``core``, unless an opt-in group names it).

    A spec of :data:`RETIRED_SPECS` keeps the group it ran in.
    """
    if name in RETIRED_SPECS:
        return RETIRED_SPECS[name][0]
    return next((g for g, names in {**GROUPS, **GROUP_SPECS}.items() if name in names), "core")


def load_units(src: Path) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Every unit result file under ``src`` and the files that could not be read (``meta_*`` excluded)."""
    out, bad = [], []
    for p in sorted(src.rglob("*.json")):
        if p.name.startswith(("meta_", "summary", "plan")):
            continue
        try:
            d = json.loads(p.read_text())
            if not (isinstance(d, dict) and "unit" in d and "result" in d):
                raise ValueError("not a unit result")
            Unit.parse(d["unit"])
        except (OSError, ValueError) as exc:
            bad.append(f"{p}: {type(exc).__name__}: {exc}")
            continue
        out.append(d)
    return out, bad


def collect(payloads: Iterable[Dict[str, Any]]) -> Dict[Cell, Dict[str, Dict[Key, Obs]]]:
    """``cell -> strategy -> (seed, family, instance) -> Obs``; a run seen twice is an error.

    Scores as the harness aggregates them (``harness_ioh.time_score``): a
    crashed run has ``aocc = 0`` and no ``aocc_time`` of its own and scores
    ``aocc_time = 0`` too, so the time metric does not average over the
    survivors only; a run cut by a wall-clock deadline (none is set here)
    keeps both scores up to the cut; an ``EndedEarly`` run is scored on its
    short trace and is not an error.
    """
    from panobbgo.harness_ioh import run_record_from_dict, time_score

    cells: Dict[Cell, Dict[str, Dict[Key, Obs]]] = {}
    seen: Set[str] = set()
    for d in payloads:
        if d["unit"] in seen:
            raise ValueError(f"unit {d['unit']} appears twice")
        seen.add(d["unit"])
        u = Unit.parse(d["unit"])
        # Result files from before the battery seed was recorded ran on the default battery.
        if int(d.get("battery_seed", DEFAULT_BATTERY_SEED)) != u.battery:
            raise ValueError(
                f"unit {d['unit']}: battery seed {d.get('battery_seed')} in the file, {u.battery} in the id"
            )
        cell: Cell = (u.preset_token, int(d["dim"]), int(d["bm"]), int(d["q"]))
        fp = fp_label(d)
        virtual = d["result"].get("virtual") is not None
        for r in d["result"]["runs"]:
            rec = run_record_from_dict(r)
            key: Key = (int(d["seed"]), str(r["problem_kind"]), int(r["instance"]))
            t = time_score(rec) if virtual else rec.aocc_time
            obs = Obs(
                aocc=float(rec.aocc),
                aocc_time=None if t is None else float(t),
                shard=str(d.get("shard")),
                fp=fp,
                error=rec.error,
                elapsed_s=float(rec.elapsed_s or 0.0),
                crashed=rec.crashed,
                timed_out=rec.timed_out,
            )
            runs = cells.setdefault(cell, {}).setdefault(r["strategy_name"], {})
            if key in runs:
                raise ValueError(f"run {r['strategy_name']} {key} of cell {cell} appears twice")
            runs[key] = obs
    return cells


def _value(o: Obs, metric: str) -> Optional[float]:
    return o.aocc if metric == "aocc" else o.aocc_time


def seed_means(obs: Dict[Key, Obs], metric: str, keys: Optional[Iterable[Key]] = None) -> Dict[int, float]:
    """Per base seed, the mean of ``metric`` over the instances (``keys``: only those)."""
    acc: Dict[int, List[float]] = {}
    for k in keys if keys is not None else obs:
        v = _value(obs[k], metric)
        if v is not None:
            acc.setdefault(k[0], []).append(v)
    return {s: sum(v) / len(v) for s, v in sorted(acc.items())}


def mean_over_seeds(obs: Dict[Key, Obs], metric: str, keys: Optional[Iterable[Key]] = None) -> Optional[float]:
    """The mean over seeds of the per-seed instance means (``None`` without values)."""
    m = seed_means(obs, metric, keys)
    return sum(m.values()) / len(m) if m else None


def t_test(deltas: Sequence[float]) -> Tuple[float, float, float]:
    """``(mean, CI95 half-width, two-sided p)`` of a one-sample t-test of ``deltas`` against 0."""
    from panobbgo.harness_ioh import t_ci

    mean, half = t_ci(deltas)
    n = len(deltas)
    if n < 2:
        return mean, float("nan"), float("nan")
    import numpy as np
    from scipy.stats import t as t_dist

    sd = float(np.std(np.asarray(deltas, dtype=float), ddof=1))
    if sd == 0.0:
        return mean, half, (1.0 if mean == 0.0 else 0.0)
    stat = mean / (sd / math.sqrt(n))
    return mean, half, float(2.0 * t_dist.sf(abs(stat), n - 1))


def paired(a: Dict[Key, Obs], b: Dict[Key, Obs], metric: str, keys: Optional[Iterable[Key]] = None) -> Dict[str, Any]:
    """Paired-seed delta ``a - b`` of ``metric`` over their common (seed, family, instance) runs.

    Per seed the mean delta over the common instances (``keys``: only those),
    then a t-test over seeds.  ``cross_job`` / ``cross_fp``: some pair ran in
    two different jobs / FP environments — reproducibility metadata only, a
    different host is an equally valid sample.
    """
    pool = keys if keys is not None else a
    common = [k for k in pool if k in a and k in b]
    common = [k for k in common if _value(a[k], metric) is not None and _value(b[k], metric) is not None]
    per_seed: Dict[int, List[float]] = {}
    for k in common:
        per_seed.setdefault(k[0], []).append(float(_value(a[k], metric)) - float(_value(b[k], metric)))  # type: ignore[arg-type]
    deltas = [sum(v) / len(v) for _, v in sorted(per_seed.items())]
    mean, half, p = t_test(deltas)
    return {
        "n_seeds": len(deltas),
        "n_pairs": len(common),
        "delta": mean,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "p": p,
        "wins": sum(1 for d in deltas if d > 0),
        "cross_job": any(a[k].shard != b[k].shard for k in common),
        "cross_fp": any(a[k].fp != b[k].fp for k in common),
    }


def vs_spec(a: Dict[Key, Obs], base: Dict[Key, Obs], keys: Iterable[Key]) -> Dict[str, Dict[str, Any]]:
    """A secondary panobbgo spec against another panobbgo spec: per metric the :func:`paired` delta ``a - base``.

    On ``keys`` (the cell's common runs), so it pairs like every other delta
    of the cell.  The groups pair across jobs: a run's key is (seed,
    family, instance), its instance and CRN durations depend on the cell and
    seed only, and a spec's RNG streams on its ``seed_name``.  Each entry
    adds ``n_equal``, the pairs with exactly equal, **nonzero** values: a
    variant that shares ``base``'s ``seed_name`` and does not act on a cell
    (the §72 gate where it does not bind, the failure filter on a run
    without failures) is identical there, on the same FP class
    (``cross_fp`` says whether the pairs span two).  Ties at the score
    floor (both 0, e.g. ``aocc_time`` on a hard family at 20·d) say nothing
    about that and are counted apart, ``n_zero_ties``; for a spec on
    streams of its own, *equal* carries no meaning.  Descriptive:
    unadjusted, outside the Holm family.
    """
    keys = list(keys)
    out: Dict[str, Dict[str, Any]] = {}
    for m in METRICS:
        st = paired(a, base, m, keys)
        ties = [
            _value(a[k], m)
            for k in keys
            if k in a and k in base and _value(a[k], m) is not None and _value(a[k], m) == _value(base[k], m)
        ]
        st["n_equal"] = sum(1 for v in ties if v != 0.0)
        st["n_zero_ties"] = len(ties) - st["n_equal"]
        out[m] = st
    return out


def vs_headline(a: Dict[Key, Obs], headline: Dict[Key, Obs], keys: Iterable[Key]) -> Dict[str, Dict[str, Any]]:
    """A secondary panobbgo spec against :data:`HEADLINE_SPEC` (:func:`vs_spec` with the headline as base)."""
    return vs_spec(a, headline, keys)


def base_specs(payloads: Iterable[Dict[str, Any]]) -> Dict[str, str]:
    """``spec -> base spec``: the specs that draw another spec's RNG streams (``seed_name``).

    From each unit payload's ``rng_identity`` (``run`` records it); for a
    spec a payload does not cover (a result file written before it was
    recorded), from the harness registries (the specs as they are now).  A
    spec whose identity is its own name has no base.  Two payloads that
    disagree on a spec's identity are an error: its pairs would mix streams;
    so is a recorded identity that differs from the registry's when some
    payload does not record it (its ``seed_name`` changed between runs).
    """
    seen: Dict[str, str] = {}
    unknown: Set[str] = set()
    for d in payloads:
        ids = d.get("rng_identity") or {}
        for r in d["result"]["runs"]:
            name = str(r["strategy_name"])
            if name not in ids:
                unknown.add(name)
                continue
            if seen.setdefault(name, str(ids[name])) != str(ids[name]):
                raise ValueError(f"{name}: RNG identity {ids[name]!r} in {d['unit']}, {seen[name]!r} elsewhere")
    if unknown:
        registry = _registry_rng_identity()
        for name in unknown:
            fallback = registry.get(name, name)
            if seen.setdefault(name, fallback) != fallback:
                raise ValueError(
                    f"{name}: RNG identity {seen[name]!r} recorded, {fallback!r} in the registry for the files "
                    "that do not record it"
                )
    return {n: i for n, i in seen.items() if i != n}


def _registry_rng_identity() -> Dict[str, str]:
    """``spec -> rng_identity`` of every panobbgo spec the groups can run or once ran (:data:`RETIRED_SPECS`).

    The fallback of :func:`base_specs`.
    """
    from panobbgo.harness_ioh import make_ioh_strategies, make_trust_region_strategies

    specs = [*make_ioh_strategies(), *make_trust_region_strategies()]
    return {**{n: ident for n, (_, ident) in RETIRED_SPECS.items()}, **{s.name: s.rng_identity for s in specs}}


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-adjusted p-values (NaN stays NaN and is not counted)."""
    items = sorted(((p, k) for k, p in pvalues.items() if not math.isnan(p)))
    m = len(items)
    out = {k: float("nan") for k in pvalues}
    running = 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def _expected(
    cells: Dict[Cell, Dict[str, Dict[Key, Obs]]], planned_units: Optional[Sequence[str]], core_names: Sequence[str]
) -> Dict[Cell, Dict[str, Set[int]]]:
    """``cell -> strategy -> planned seeds``: from the plan, else every strategy seen, on the cell's seeds.

    A spec of :data:`RETIRED_SPECS` seen in a planned cell (an old run's files) is planned on the seeds
    its group was planned on there.
    """
    out: Dict[Cell, Dict[str, Set[int]]] = {}
    group_seeds: Dict[Tuple[Cell, str], Set[int]] = {}
    if planned_units is not None:
        for text in planned_units:
            u = Unit.parse(text)
            names = list(GROUPS[u.group]) + list(GROUP_SPECS.get(u.group, ()))
            names += list(core_names) if u.group == "core" else []
            cell: Cell = (u.preset_token, u.dim, u.bm, u.q)
            per = out.setdefault(cell, {})
            for n in names:
                per.setdefault(n, set()).add(u.seed)
            group_seeds.setdefault((cell, u.group), set()).add(u.seed)
        for cell, strats in cells.items():
            for n in strats:
                if n in RETIRED_SPECS and cell in out and n not in out[cell]:
                    out[cell][n] = set(group_seeds.get((cell, RETIRED_SPECS[n][0]), set()))
    for cell, strats in cells.items():
        if planned_units is None or cell not in out:
            seeds = {k[0] for obs in strats.values() for k in obs}
            per = out.setdefault(cell, {})
            for n in strats:
                per.setdefault(n, set()).update(seeds)
    return out


def _status(obs: Dict[Key, Obs], seeds: Set[int], instances: Set[Tuple[str, int]]) -> Dict[str, Any]:
    """Completeness and errors of one strategy on one cell."""
    have = {k[0] for k in obs}
    complete = all((s, f, i) in obs for s in seeds for f, i in instances)
    return {
        "n_seeds": len(have & seeds),
        "planned_seeds": len(seeds),
        "complete": complete,
        "errors": sum(1 for o in obs.values() if o.hard_error),
        "ended_early": sum(1 for o in obs.values() if o.error and not o.hard_error),
        "timed_out": sum(1 for o in obs.values() if o.timed_out),
    }


#: The family the ex-ellipsoid view leaves out: the free preset's one exactly
#: quadratic family (the failure preset's ``ellipsoid_*`` too), which a
#: quadratic model solves exactly and which can decide a five-family mean on
#: its own (DISCOVERY §66).
EX_FAMILY = "ellipsoid"


def is_ex_family(family: str) -> bool:
    """Whether ``family`` is :data:`EX_FAMILY` or a variant of it (``ellipsoid_fhs_crash``)."""
    return family == EX_FAMILY or family.startswith(EX_FAMILY + "_")


def ex_ellipsoid(strats: Dict[str, Dict[Key, Obs]], pool: Sequence[str], common: Set[Key]) -> Optional[Dict[str, Any]]:
    """The cell without the ellipsoid family: descriptive, not part of the Holm family.

    On the cell's common runs minus the :data:`EX_FAMILY` instances: every
    strategy's means, the pool's best **re-selected** on these means (per
    metric; the pool itself is the cell's), and each panobbgo spec's
    paired delta against it.  ``None`` when the cell has no such family or
    nothing else.
    """
    keys = {k for k in common if not is_ex_family(k[1])}
    if not keys or len(keys) == len(common):
        return None
    means: Dict[str, Dict[str, Optional[float]]] = {
        n: {m: mean_over_seeds(obs, m, [k for k in obs if k in keys]) for m in METRICS} for n, obs in strats.items()
    }

    def score(n: str, m: str) -> float:
        v = means[n][m]
        return -1.0 if v is None else v

    best = {m: max(pool, key=lambda n: score(n, m), default=None) for m in METRICS}
    rows: Dict[str, Any] = {}
    for n, obs in strats.items():
        row: Dict[str, Any] = dict(means[n])
        if not is_external(n):
            row["vs_pool_best"] = {m: paired(obs, strats[b], m, keys) if (b := best[m]) else None for m in METRICS}
        rows[n] = row
    return {
        "excluded": sorted({k[1] for k in common if is_ex_family(k[1])}),
        "n_common": len(keys),
        "pool_best": best,
        "strategies": rows,
    }


def summarize(
    cells: Dict[Cell, Dict[str, Dict[Key, Obs]]],
    planned_units: Optional[Sequence[str]] = None,
    core_names: Sequence[str] = (),
    bases: Optional[Dict[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """The per-cell analysis (see :func:`aggregate`); ``bases``: :func:`base_specs`."""
    bases = bases or {}
    expected = _expected(cells, planned_units, core_names)
    # The cell's instance set: every (family, instance) any strategy ran on it.
    instances = {c: {(k[1], k[2]) for obs in s.values() for k in obs} for c, s in cells.items()}
    status = {
        c: {n: _status(obs, expected[c].get(n, set()), instances[c]) for n, obs in s.items()} for c, s in cells.items()
    }

    # The fixed pool per (preset token, dim, bm): the externals that ran in EVERY q
    # cell of it without a crashed run, so best-of does not change with q
    # because the pool changed.  A missing unit (a cut shard) does not
    # exclude: the comparisons run on the common runs instead (below).  Only
    # the q cells where some external ran count: a q cell that only panobbgo
    # specs ran (e.g. the opt-in trq group at a q the grid of record left out)
    # must not empty the pool of its (preset, dim, bm).
    groups: Dict[Tuple[str, int, int], List[Cell]] = {}
    for c in cells:
        if any(is_external(n) for n in cells[c]):
            groups.setdefault(c[:3], []).append(c)
    pool: Dict[Tuple[str, int, int], List[str]] = {}
    excluded: Dict[Tuple[str, int, int], Dict[str, str]] = {}
    for g, cs in groups.items():
        why: Dict[str, List[str]] = {}
        names = sorted({n for c in cs for n in cells[c] if is_external(n)})
        for n in names:
            for c in sorted(cs, key=lambda c: c[3]):
                st = status[c].get(n)
                problem = "absent" if st is None else "errors" if st["errors"] else ""
                if problem:
                    why.setdefault(n, []).append(f"{problem} at q={c[3]}")
        pool[g] = sorted(set(names) - set(why))
        excluded[g] = {n: ", ".join(r) for n, r in why.items()}

    out: Dict[str, Dict[str, Any]] = {}
    for c in sorted(cells):
        token, dim, bm, q = c
        preset, battery = parse_preset_token(token)
        strats = cells[c]
        hm = headline_metric(q)
        # A q cell no external ran (only panobbgo specs) has an empty pool; elsewhere this keeps the whole pool.
        cell_pool = [n for n in pool.get(c[:3], []) if n in strats]
        # The common runs: the (seed, family, instance) keys present for the
        # headline spec and every pool member.  Every mean, best-of and delta
        # below is taken on them (each pair on its intersection with them), so
        # one cut shard shrinks n instead of emptying the pool.
        anchors = [n for n in [HEADLINE_SPEC, *cell_pool] if n in strats]
        common: Set[Key] = (
            set.intersection(*(set(strats[n]) for n in anchors))
            if anchors
            else {k for obs in strats.values() for k in obs}
        )
        planned_seeds = expected[c].get(HEADLINE_SPEC) or set().union(*expected[c].values())
        planned_runs = len(planned_seeds) * len(instances[c])
        rows: Dict[str, Any] = {}
        for name, obs in strats.items():
            keys = [k for k in obs if k in common]
            fams: Dict[str, Dict[str, Optional[float]]] = {}
            for fam in sorted({k[1] for k in keys}):
                fk = [k for k in keys if k[1] == fam]
                fams[fam] = {m: mean_over_seeds(obs, m, fk) for m in METRICS}
            rows[name] = {
                "label": label(name),
                "external": is_external(name),
                "group": group_of(name),
                "in_pool": name in cell_pool,
                **status[c][name],
                "n_common": len(keys),
                "seconds_per_run": sum(o.elapsed_s for o in obs.values()) / len(obs) if obs else None,
                **{m: mean_over_seeds(obs, m, keys) for m in METRICS},
                "per_family": fams,
            }
        best = {
            m: max(cell_pool, key=lambda n: rows[n][m] if rows[n][m] is not None else -1.0, default=None)
            for m in METRICS
        }
        flags = []
        if not any(is_external(n) for n in strats):
            flags.append("empty pool: no external ran in this cell (panobbgo specs only)")
        elif not cell_pool:
            flags.append("empty pool: no external ran error-free in every q cell")
        if len(common) < planned_runs:
            flags.append(f"n = {len(common)} common runs, below the plan's {planned_runs}")
        # Flag every external outside the pool that scores above the pool's best (it is a reference row).
        for m in METRICS:
            b = best[m]
            if b is None or rows[b][m] is None:
                continue
            for n in sorted(strats):
                if is_external(n) and n not in cell_pool and rows[n][m] is not None and rows[n][m] > rows[b][m]:
                    reason = excluded.get(c[:3], {}).get(n, "?")
                    flags.append(f"{m}: {label(n)} scores above the pool's best but is outside the pool ({reason})")
        externals = [n for n in strats if is_external(n)]
        for name in strats:
            if is_external(name):
                continue
            r = rows[name]
            # Secondary specs against the headline spec, on the same common runs (descriptive, outside Holm).
            r["vs_headline"] = (
                vs_headline(strats[name], strats[HEADLINE_SPEC], common)
                if name != HEADLINE_SPEC and HEADLINE_SPEC in strats
                else None
            )
            # Against the spec whose RNG streams it draws (its seed_name), when that spec ran here:
            # the paired delta then carries only the option (descriptive, outside Holm).
            base = bases.get(name)
            if base is None or base == name or base not in strats or is_external(base):
                base = None
            r["base_spec"] = base
            r["vs_base"] = vs_spec(strats[name], strats[base], common) if base is not None else None
            r["vs"] = {e: {m: paired(strats[name], strats[e], m, common) for m in METRICS} for e in externals}
            r["vs_pool_best"] = {}
            for m in METRICS:
                bm_name = best[m]
                r["vs_pool_best"][m] = paired(strats[name], strats[bm_name], m, common) if bm_name else None
            best_hm = best[hm]
            if best_hm:
                bo = strats[best_hm]
                r["per_family_vs_pool_best"] = {
                    fam: paired(strats[name], bo, hm, [k for k in common if k[1] == fam]) for fam in r["per_family"]
                }
        planned_names = sorted(expected[c])
        ex = ex_ellipsoid(strats, cell_pool, common)
        out[f"{token}/d{dim}/b{bm}/q{q}"] = {
            "preset": preset,
            "battery_seed": battery,
            "dim": dim,
            "bm": bm,
            "q": q,
            "headline_metric": hm,
            "pool": cell_pool,
            "pool_excluded": excluded.get(c[:3], {}),
            "pool_best": best,
            "n_common": len(common),
            "n_common_seeds": len({k[0] for k in common}),
            "planned_runs": planned_runs,
            "planned_seeds": len(planned_seeds),
            "flags": flags,
            "planned": planned_names,
            "present": sorted(strats),
            "missing": sorted(set(planned_names) - set(strats)),
            "strategies": rows,
            "ex_ellipsoid": ex,
        }
    # Holm over the headline set: the headline spec vs the pool's best, per cell, on the headline metric.
    ps = {
        k: v["strategies"][HEADLINE_SPEC]["vs_pool_best"][v["headline_metric"]]["p"]
        for k, v in out.items()
        if HEADLINE_SPEC in v["strategies"] and v["strategies"][HEADLINE_SPEC]["vs_pool_best"][v["headline_metric"]]
    }
    adjusted = holm(ps)
    for k, v in out.items():
        v["headline"] = None
        if k in ps:
            st = v["strategies"][HEADLINE_SPEC]["vs_pool_best"][v["headline_metric"]]
            v["headline"] = {**st, "p_holm": adjusted[k], "vs": v["pool_best"][v["headline_metric"]]}
    return out


def aggregate(src: Path, planned_units: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """The summary of every unit result under ``src`` (``planned_units``: the plan's unit ids).

    Per cell (preset token, dim, bm, q; the token is ``<preset>[-<battery>]``,
    :func:`preset_token`):

    * the **pool**: the externals that ran in every q cell of the (preset
      token, dim, bm) with no crashed or timed-out run — fixed across q, so a delta
      does not move with q because the pool changed.  Others (SMAC at q = 1,
      a baseline left out of some cells, one with errors) are reference rows;
    * the **common runs**: the (seed, family, instance) keys present for the
      headline spec and every pool member.  A missing unit (a cut shard)
      keeps its strategy in the pool and shrinks these instead; the cell is
      flagged when they fall below the plan;
    * on the common runs: every strategy's mean AOCC and ``aocc_time`` (mean
      over seeds of the per-seed instance mean; a crashed run scores 0 on
      both), per-family means, seeds against the plan, errors; for every
      panobbgo spec the paired-seed delta against the pool's best (per
      metric) and against every external, and per family against the pool's
      best on the headline metric;
    * the headline: :data:`HEADLINE_SPEC` against the pool's best on
      :func:`headline_metric`, Holm-adjusted over the cells;
    * ``ex_ellipsoid``: the same without the :data:`EX_FAMILY` instances,
      the pool's best re-selected on them, descriptive (unadjusted, outside
      the Holm family; :func:`ex_ellipsoid`);
    * ``vs_headline`` per secondary panobbgo spec: its paired delta against
      :data:`HEADLINE_SPEC` on the common runs, per metric (descriptive,
      unadjusted, outside the Holm family; :func:`vs_headline`).  This is
      how an opt-in candidate (the TRQ variants; the §72 gate until §73) is judged;
    * ``vs_base`` (with ``base_spec``) per panobbgo spec that draws another
      spec's RNG streams (its ``seed_name``, :func:`base_specs`) when that
      spec ran in the cell: the same paired delta against it, so the delta
      carries only the variant's option (``RoundRobin_TRQ_r05`` / ``_fa``
      − ``RoundRobin_TRQ``; for the variants of the headline spec
      it repeats ``vs_headline``).  Descriptive, outside the Holm family.

    Every panobbgo spec other than :data:`HEADLINE_SPEC` is secondary, the
    opt-in candidates of the ``trq`` group (:data:`TRQ_SPECS`) included:
    never in the pool, never the headline.

    Calibration units (``run --calibration``) are left out of all of this and
    reported apart (``calibration``: s/run and scores per unit).
    """
    from panobbgo.harness_ioh import make_ioh_strategies

    payloads, unreadable = load_units(src)
    if not payloads:
        raise ValueError(f"no unit result files under {src}")
    metas = []
    for p in sorted(src.rglob("meta_*.json")):
        try:
            metas.append(json.loads(p.read_text()))
        except (OSError, ValueError) as exc:
            unreadable.append(f"{p}: {type(exc).__name__}: {exc}")
    calibration = [d for d in payloads if d.get("calibration")]
    payloads = [d for d in payloads if not d.get("calibration")]
    if not payloads:
        raise ValueError(f"no grid unit result files under {src} (only calibration units)")
    cells = collect(payloads)
    done = {d["unit"] for d in payloads}
    missing = sorted(set(planned_units or []) - done)
    fp_by_shard = {str(d.get("shard")): fp_label(d) for d in payloads}
    return {
        "created": datetime.now(tz=timezone.utc).isoformat(),
        "git_sha": sorted({str(d.get("git_sha")) for d in payloads}),
        "github_run_id": sorted({str(m.get("github_run_id")) for m in metas if m.get("github_run_id")}),
        "units": len(payloads),
        "missing_units": missing,
        "failed_units": sorted({u for m in metas for u in m.get("failed", [])}),
        "unreadable_files": unreadable,
        "fp_classes": {
            fp: sorted(s for s, f in fp_by_shard.items() if f == fp) for fp in sorted(set(fp_by_shard.values()))
        },
        "virtual": {"duration": DURATION, "sigma": SIGMA, "policy": "async", "durations": "crn"},
        "headline_spec": HEADLINE_SPEC,
        # Per preset token (preset and battery seed): what the header states.
        "battery_seeds": {
            t: parse_preset_token(t)[1] for t in sorted({Unit.parse(d["unit"]).preset_token for d in payloads})
        },
        "cells": summarize(cells, planned_units, [s.name for s in make_ioh_strategies()], base_specs(payloads)),
        "calibration": calibration_rows(calibration),
    }


def calibration_rows(payloads: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Per calibration unit and strategy: seconds per run and the mean scores (no comparison)."""
    out = []
    for d in sorted(payloads, key=lambda d: d["unit"]):
        by: Dict[str, List[Dict[str, Any]]] = {}
        for r in d["result"]["runs"]:
            by.setdefault(r["strategy_name"], []).append(r)
        for name, runs in sorted(by.items()):
            times = [float(r["aocc_time"]) for r in runs if r.get("aocc_time") is not None]
            out.append(
                {
                    "unit": d["unit"],
                    "strategy": name,
                    "runs": len(runs),
                    "unit_minutes": float(d.get("elapsed_s") or 0.0) / 60.0,
                    "seconds_per_run": sum(float(r.get("elapsed_s") or 0.0) for r in runs) / len(runs),
                    "aocc": sum(float(r["aocc"]) for r in runs) / len(runs),
                    "aocc_time": sum(times) / len(times) if times else None,
                    "errors": sum(1 for r in runs if r.get("error")),
                    "fp": fp_label(d),
                }
            )
    return out


def _fmt(x: Optional[float], nd: int = 3) -> str:
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _fmt_delta(st: Optional[Dict[str, Any]]) -> str:
    if not st or st["n_seeds"] == 0:
        return "–"
    lo, hi = st["ci_low"], st["ci_high"]
    ci = "" if math.isnan(lo) else f" [{lo:+.3f},{hi:+.3f}]"
    return f"{st['delta']:+.3f}{ci} {st['wins']}/{st['n_seeds']}"


def _equal(st: Dict[str, Any]) -> str:
    """The *equal* column of a :func:`vs_spec` entry: equal nonzero pairs / pairs, ties at 0, cross-FP mark."""
    z = st["n_zero_ties"]
    return f"{st['n_equal']}/{st['n_pairs']}{f' (+{z} at 0)' if z else ''}{' (FP)' if st['cross_fp'] else ''}"


def _seeds(r: Dict[str, Any]) -> str:
    mark = "" if r["complete"] else "!"
    return f"{r['n_seeds']}/{r['planned_seeds']}{mark}"


def _battery_line(summary: Dict[str, Any]) -> str:
    """The header line naming each preset's battery seed (a summary without the field: the default battery)."""
    seeds = summary.get("battery_seeds") or {}
    parts = [
        f"`{t}` {seed}" + (" (default)" if seed == DEFAULT_BATTERY_SEED else " (not the default battery)")
        for t, seed in seeds.items()
    ]
    return (
        "Battery seed (the problem instances; the base seeds move only the optimisers' and the durations' "
        "streams): " + ("; ".join(parts) if parts else f"{DEFAULT_BATTERY_SEED} (default)") + "."
    )


def summary_markdown(summary: Dict[str, Any]) -> str:
    """The summary as Markdown: the headline table, the per-family table, then one table per cell."""
    hs = summary["headline_spec"]
    lines = [
        "# Expensive-track measurement",
        "",
        f"Commit {', '.join(s[:7] for s in summary['git_sha'])}; run {', '.join(summary['github_run_id']) or 'local'}; "
        f"{summary['units']} unit(s); missing {len(summary['missing_units'])}, failed "
        f"{len(summary['failed_units'])}, unreadable files {len(summary['unreadable_files'])}.",
        f"Virtual clock: async policy, {summary['virtual']['duration']} durations "
        f"(sigma {summary['virtual']['sigma']}), common random numbers per cell (the i-th dispatch takes the same "
        "time for every strategy); `aocc_time` over the horizon budget/q mean durations.",
        _battery_line(summary),
        "",
        "**How to read this.**",
        f"- Pre-declared: the headline spec is `{hs}`; the other panobbgo specs are secondary.  The headline "
        "metric is AOCC at q = 1 and `aocc_time` at q > 1; tables are sorted by it.",
        "- Δ = panobbgo spec − reference: the mean over seeds of the per-seed instance-mean delta, t-CI95 over "
        "seeds, wins/seeds.  A crashed run scores 0 on both metrics; a run cut by a wall-clock deadline (none "
        "is set in this workflow) would keep its scores up to the cut; an `EndedEarly` run is scored on its "
        "short trace and is not an error.",
        "- Every mean and Δ of a cell is taken on its *common runs*: the (seed, instance) keys present for the "
        "headline spec and every pool member (each pair on its intersection with them).  `n` counts them against "
        "the plan; a cell below the plan is flagged.  A missing unit shrinks n, it does not exclude a baseline.",
        "- *Pool best*: the best external of a pool fixed per (preset, dim, budget) — the externals present, "
        "run in every q cell with no crashed run — so the reference does not change with q because a baseline "
        "is missing at some q.  SMAC (q = 1 only) and baselines left out of some cells are reference rows.",
        "- The pool's best is a selected maximum over several baselines, which favours the baseline side.",
        f"- Multiplicity: many cells, specs and baselines are compared.  Only the headline set (`{hs}` vs the "
        "pool's best, per cell, on the headline metric) is Holm-adjusted (p_holm); every other CI is "
        "unadjusted and descriptive.  With 5 seeds, wins/5 alone cannot be significant (5/5 has p = 0.0625 "
        "two-sided in a sign test).",
        "- The CIs are over optimizer seeds and conditional on the fixed instances: they do not generalize "
        "over problem instances beyond the 3 per family.",
        "- `n/planned` counts seeds against the plan; `!` marks a strategy missing some (seed, instance) run.",
        f"- *Best other panobbgo*: the best secondary panobbgo spec of the cell (the opt-in candidates of the "
        f"`trq` group too, when its units are aggregated here), with its Δ vs the pool best.  The table without "
        f"the {EX_FAMILY} family and the table of the secondary specs against `{hs}` are descriptive: read them "
        "next to the headline, not instead of it.",
        "",
        "FP environments (per shard): "
        + "; ".join(f"{fp}: {len(shards)} shard(s)" for fp, shards in summary["fp_classes"].items())
        + ".  Comparisons across jobs are ordinary samples; the environment is reproducibility metadata.",
        "",
        "## Headline",
        "",
        f"| cell | metric | n (runs/plan) | pool best | {hs} | Δ [CI95] wins | p | p_holm | best other panobbgo "
        "| errors pb/ext | flags |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, c in summary["cells"].items():
        rows, hm = c["strategies"], c["headline_metric"]
        b = c["pool_best"][hm]
        h = rows.get(hs)
        others = [(r[hm], n) for n, r in rows.items() if not r["external"] and n != hs and r[hm] is not None]
        other = max(others)[1] if others else None
        err_pb = sum(r["errors"] for r in rows.values() if not r["external"])
        err_ext = sum(r["errors"] for r in rows.values() if r["external"])
        hl = c["headline"]
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    hm,
                    f"{c['n_common']}/{c['planned_runs']}{'' if c['n_common'] >= c['planned_runs'] else '!'}",
                    f"{label(b)} {_fmt(rows[b][hm])} ({_seeds(rows[b])})" if b else "–",
                    f"{_fmt(h[hm])} ({_seeds(h)})" if h else "–",
                    _fmt_delta(hl),
                    _fmt(hl["p"]) if hl else "–",
                    _fmt(hl["p_holm"]) if hl else "–",
                    f"{other} {_fmt(rows[other][hm])} {_fmt_delta(rows[other]['vs_pool_best'][hm])}" if other else "–",
                    f"{err_pb}/{err_ext}",
                    "; ".join(c["flags"]) or "",
                ]
            )
            + " |"
        )
    ex_cells = {name: c for name, c in summary["cells"].items() if c.get("ex_ellipsoid")}
    if ex_cells:
        lines += [
            "",
            f"## Without the {EX_FAMILY} family (descriptive)",
            "",
            f"The headline table on the common runs minus the {EX_FAMILY} instances: the one exactly quadratic "
            "family, which a quadratic model solves exactly and which can decide a family mean on its own "
            "(DISCOVERY §66).  The pool is the cell's; its best is re-selected on these runs.  **Descriptive**: "
            "unadjusted, not part of the Holm family above, which stays over all families.",
            "",
            f"| cell | metric | n (runs) | pool best | {hs} | Δ [CI95] wins | best other panobbgo |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, c in ex_cells.items():
            ex, hm = c["ex_ellipsoid"], c["headline_metric"]
            rows = ex["strategies"]
            b = ex["pool_best"][hm]
            h = rows.get(hs)
            others = [(r[hm], n) for n, r in rows.items() if not is_external(n) and n != hs and r[hm] is not None]
            other = max(others)[1] if others else None
            lines.append(
                "| "
                + " | ".join(
                    [
                        name,
                        hm,
                        str(ex["n_common"]),
                        f"{label(b)} {_fmt(rows[b][hm])}" if b else "–",
                        _fmt(h[hm]) if h else "–",
                        _fmt_delta(h["vs_pool_best"][hm]) if h else "–",
                        f"{other} {_fmt(rows[other][hm])} {_fmt_delta(rows[other]['vs_pool_best'][hm])}"
                        if other
                        else "–",
                    ]
                )
                + " |"
            )
    vs_rows = [
        (name, c, n, r)
        for name, c in summary["cells"].items()
        for n, r in sorted(c["strategies"].items(), key=lambda kv: (kv[1]["group"], kv[0]))
        if r.get("vs_headline")
    ]
    if vs_rows:
        lines += [
            "",
            f"## Secondary panobbgo specs − {hs} (descriptive)",
            "",
            f"Every other panobbgo spec (the opt-in candidates of the `trq` group too) against `{hs}`, paired over "
            "seeds on the cell's common runs, on the headline metric and on AOCC (at q = 1 they are the same).  "
            "This is where an opt-in candidate is judged against the spec it would replace or join.  "
            "*equal*: pairs with exactly equal, nonzero headline-metric values (ties at 0 are shown apart, `+k at 0`); "
            "it means something only for a variant sharing the headline's `seed_name` (e.g. "
            "`RegimeGate_oracle`), which is identical where its option does not act — on the same FP class: "
            "`(FP)` marks pairs across two FP classes, where equal runs may differ in the last bits.  "
            "**Descriptive**: unadjusted, not part of the Holm family.  The `RoundRobin_TRQ` specs are nearly "
            "seed-invariant at q = 1 (box-centre start), so their q = 1 CIs carry little.",
            "",
            "| cell | spec | group | n (pairs) | metric | Δ metric [CI95] wins | Δ AOCC [CI95] wins | equal |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, c, n, r in vs_rows:
            hm = c["headline_metric"]
            st = r["vs_headline"]
            lines.append(
                f"| {name} | {label(n)} | {r['group']} | {st[hm]['n_pairs']} | {hm} | {_fmt_delta(st[hm])} | "
                f"{_fmt_delta(st['aocc'])} | {_equal(st[hm])} |"
            )
    base_rows = [
        (name, c, n, r)
        for name, c in summary["cells"].items()
        for n, r in sorted(c["strategies"].items(), key=lambda kv: (kv[1].get("base_spec") or "", kv[0]))
        if r.get("vs_base") and r.get("base_spec") != hs
    ]
    if base_rows:
        lines += [
            "",
            "## Variants − their base spec (same RNG streams, descriptive)",
            "",
            "Every panobbgo spec that draws another spec's RNG streams (its `seed_name`) against that spec, paired "
            "over seeds on the cell's common runs, in the format of the table above: the delta carries only the "
            "variant's option (e.g. `RoundRobin_TRQ_r05`, `RoundRobin_TRQ_fa` − "
            f"`RoundRobin_TRQ`).  Variants of `{hs}` are in the table above.  *equal*: a variant is identical "
            "where its option does not act (the failure filter on a run without failures) — on the same FP "
            "class, `(FP)` marks pairs across two.  **Descriptive**: unadjusted, not part of the Holm family.  "
            "`RoundRobin_TRQ` is nearly seed-invariant at q = 1 (box-centre start): there the CI is the variant's "
            "own seed spread on fixed instances.",
            "",
            "| cell | spec | base | n (pairs) | metric | Δ metric [CI95] wins | Δ AOCC [CI95] wins | equal |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for name, c, n, r in base_rows:
            hm = c["headline_metric"]
            st = r["vs_base"]
            lines.append(
                f"| {name} | {label(n)} | {label(r['base_spec'])} | {st[hm]['n_pairs']} | {hm} | "
                f"{_fmt_delta(st[hm])} | {_fmt_delta(st['aocc'])} | {_equal(st[hm])} |"
            )
    fams = sorted({f for c in summary["cells"].values() for r in c["strategies"].values() for f in r["per_family"]})
    lines += [
        "",
        f"## Per family: {hs} − pool best (headline metric)",
        "",
        "Δ per family (paired over seeds on that family's instances); the roadmap claim is *never much worse on "
        "any class*, so read the minimum of each row.",
        "",
        "| cell | " + " | ".join(fams) + " |",
        "|---|" + "---|" * len(fams),
    ]
    for name, c in summary["cells"].items():
        h = c["strategies"].get(hs) or {}
        pf = h.get("per_family_vs_pool_best") or {}
        lines.append("| " + name + " | " + " | ".join(_fmt_delta(pf.get(f)) for f in fams) + " |")
    for name, c in summary["cells"].items():
        rows, hm = c["strategies"], c["headline_metric"]
        b = c["pool_best"][hm]
        strongest = sorted(
            (n for n in rows if rows[n]["external"] and n != b and rows[n][hm] is not None),
            key=lambda n: -rows[n][hm],
        )[:2]
        refs = ([b] if b else []) + strongest
        lines += [
            "",
            f"### {name} (headline: {hm})",
            "",
            f"Pool: {', '.join(label(n) for n in c['pool']) or '(empty)'}.  Pool best: AOCC "
            f"{label(c['pool_best']['aocc']) if c['pool_best']['aocc'] else '–'}, aocc_time "
            f"{label(c['pool_best']['aocc_time']) if c['pool_best']['aocc_time'] else '–'}.  "
            f"Planned {len(c['planned'])} strategies, present {len(c['present'])}"
            + (f"; missing: {', '.join(label(n) for n in c['missing'])}" if c["missing"] else "")
            + ".",
            "",
            "| strategy | seeds | AOCC | aocc_time | "
            + " | ".join(f"Δ {hm} vs {label(n)}{' (pool best)' if n == b else ''}" for n in refs)
            + " | errors | s/run |",
            "|---|---|---|---|" + "---|" * len(refs) + "---|---|",
        ]
        for n in sorted(rows, key=lambda n: -(rows[n][hm] if rows[n][hm] is not None else -1.0)):
            r = rows[n]
            name_cell = f"**{label(n)}**" if n == hs else label(n)
            if r["external"]:
                name_cell += " (pool)" if r["in_pool"] else " (reference)"
            deltas = [("–" if r["external"] else _fmt_delta(r["vs"][e][hm])) for e in refs]
            lines.append(
                f"| {name_cell} | {_seeds(r)} | {_fmt(r['aocc'])} | {_fmt(r['aocc_time'])} | "
                + " | ".join(deltas)
                + f" | {r['errors']} | {_fmt(r['seconds_per_run'], 1)} |"
            )
    if summary.get("calibration"):
        lines += [
            "",
            "## Calibration",
            "",
            "Extra units run to calibrate the cost model (`--extra-units`): not part of the grid, not in any "
            "comparison above.",
            "",
            "| unit | strategy | runs | unit min | s/run | AOCC | aocc_time | errors | FP |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for r in summary["calibration"]:
            lines.append(
                f"| {r['unit']} | {label(r['strategy'])} | {r['runs']} | {_fmt(r['unit_minutes'], 1)} | "
                f"{_fmt(r['seconds_per_run'], 1)} | {_fmt(r['aocc'])} | {_fmt(r['aocc_time'])} | {r['errors']} | "
                f"{r['fp']} |"
            )
    if summary["missing_units"] or summary["failed_units"] or summary["unreadable_files"]:
        lines += ["", "## Missing / failed units, unreadable files", ""]
        lines += [f"- missing: {u}" for u in summary["missing_units"]]
        lines += [f"- failed: {u}" for u in summary["failed_units"]]
        lines += [f"- unreadable: {u}" for u in summary["unreadable_files"]]
    return "\n".join(lines) + "\n"


def cmd_aggregate(args: argparse.Namespace) -> int:
    planned = None
    if args.plan:
        data = json.loads(Path(args.plan).read_text())
        entries = data["include"] if isinstance(data, dict) else data
        # Calibration entries are not part of the grid: their units are not "planned" for the analysis.
        planned = [u for e in entries if not e.get("calibration") for u in e["units"].split(";") if u]
    summary = aggregate(Path(args.src), planned)
    out = Path(args.out_dir)
    write_atomic(out / "summary.json", json.dumps(summary, indent=2, default=float) + "\n")
    md = summary_markdown(summary)
    write_atomic(out / "summary.md", md)
    print(md)
    problems = {k: len(summary[k]) for k in ("missing_units", "failed_units", "unreadable_files") if summary[k]}
    if problems:
        print("warning: " + ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in problems.items()), file=sys.stderr)
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _grid_args(p: argparse.ArgumentParser) -> None:
    """The grid arguments ``plan`` and ``cost`` share."""
    p.add_argument("--seeds", default="5", help="A count (the first N of the decision roster) or a comma list.")
    p.add_argument("--presets", default="free", help="Comma list of: free, failure, wide (wide: opt-in).")
    p.add_argument("--budgets", default="20,100", help="Budget multipliers (budget = bm*dim).")
    p.add_argument("--dims", default="", help="Restrict the presets' dimensions (default: all of them).")
    p.add_argument(
        "--battery-seed",
        default="",
        help=f"The battery seed of every preset's instances (default, empty: {DEFAULT_BATTERY_SEED}, the "
        "fixed development battery of record); another seed draws another battery and tags the unit ids "
        "(<preset>-<seed>).",
    )
    p.add_argument("--qs", default="1,4,16,64", help="Virtual worker counts; q <= bm only.")
    p.add_argument(
        "--groups",
        default="all",
        help=f"'all' (= {','.join(DEFAULT_GROUPS)}) or a comma list of: {', '.join(GROUPS)} (trq: the opt-in candidates).",
    )
    p.add_argument(
        "--extra-units", default="", help="';'-joined unit ids run in shards of their own (calibration runs)."
    )
    p.add_argument("--runner-cores", type=int, default=4, help="Processes per runner (default 4).")
    p.add_argument(
        "--target-minutes",
        type=float,
        default=TARGET_MINUTES,
        help=f"Estimated wall minutes per shard (default {TARGET_MINUTES:g}); a plan with a shard above it is refused.",
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("plan", help="Print the job matrix (JSON).")
    _grid_args(pl)
    pl.set_defaults(func=cmd_plan)

    co = sub.add_parser("cost", help="Print the estimated cost of a plan per group (markdown).")
    _grid_args(co)
    co.set_defaults(func=cmd_cost)

    rn = sub.add_parser("run", help="Run the units of one shard.")
    rn.add_argument("--units", required=True, help="';'-joined unit ids.")
    rn.add_argument("--shard", default="local", help="Shard name (the meta file's suffix).")
    rn.add_argument("--out-dir", required=True)
    rn.add_argument("--jobs", type=int, default=0, help="Worker processes (default: all cores).")
    rn.add_argument("--progress", action="store_true", help="Print a line per run.")
    rn.add_argument("--no-nice", action="store_true", help="Do not raise the niceness to 15.")
    rn.add_argument(
        "--calibration",
        action="store_true",
        help="Mark the results as calibration runs (plan's extra units): timed and reported apart, not analysed.",
    )
    rn.set_defaults(func=cmd_run)

    ag = sub.add_parser("aggregate", help="Summarize downloaded shard results.")
    ag.add_argument("src")
    ag.add_argument("--out-dir", default="measure-summary")
    ag.add_argument("--plan", help="The planned matrix (plan's JSON): seeds against the plan, missing units.")
    ag.set_defaults(func=cmd_aggregate)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
