# -*- coding: utf8 -*-
# Copyright 2026 Harald Schilly <harald.schilly@gmail.com>
"""DISCOVERY §77: ``RoundRobin_TRQ_aware`` and ``_fa`` against ``RoundRobin_TRQ`` per cell and family.

Descriptive (unadjusted), on the cell's headline metric, from the unit files of run 36535041375
(release ``measure-2026-09-29-failure-4001``), where ``RoundRobin_TRQ`` is the arm without its
failure handling.  Usage, with the tarball unpacked into ``MAIN_DIR``::

    uv run python planning/results/2026-09-29-measure-failure-4001/family_table.py MAIN_DIR
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
import measure as ms  # noqa: E402


def fmt(st: dict) -> str:
    return f"{st['delta']:+.3f} [{st['ci_low']:+.3f}, {st['ci_high']:+.3f}] {st['wins']}/{st['n_seeds']}"


def main(main_dir: str) -> None:
    payloads, bad = ms.load_units(Path(main_dir))
    if bad:
        raise SystemExit(f"unreadable: {bad}")
    print("| cell | family | TRQ | _aware | _aware − TRQ | _fa − TRQ | _fa − _aware |")
    print("|---|---|---|---|---|---|---|")
    for (preset, dim, bm, q), strats in sorted(ms.collect(payloads).items()):
        m = "aocc" if q == 1 else "aocc_time"
        base, aware, fa = (strats[n] for n in ("RoundRobin_TRQ", "RoundRobin_TRQ_aware", "RoundRobin_TRQ_fa"))
        for fam in ["all", *sorted({k[1] for k in base})]:
            keys = {k for k in base if fam in ("all", k[1])}
            means = [ms.mean_over_seeds(s, m, keys) for s in (base, aware)]
            deltas = [fmt(ms.paired(a, b, m, keys)) for a, b in ((aware, base), (fa, base), (fa, aware))]
            print(f"| d{dim}/q{q} | {fam} | {means[0]:.3f} | {means[1]:.3f} | {' | '.join(deltas)} |")


if __name__ == "__main__":
    main(sys.argv[1])
