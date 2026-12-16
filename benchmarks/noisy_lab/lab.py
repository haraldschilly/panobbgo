# Copyright 2026 Harald Schilly <harald.schilly@gmail.com>
# ruff: noqa: E731, E741
"""Quick noisy-optimization lab: ask/tell methods, true regret of the *recommended* point.

Noise sd is ``rho`` times the IQR of f over the box; the regret is divided by the
same IQR.  Score: log10(regret / IQR), clipped to [-8, 1]; lower is better.
"""

from __future__ import annotations
import argparse
import json
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np

warnings.filterwarnings("ignore")
CHECK = (0.25, 0.5, 1.0)


def problems(dims, instances):
    from panobbgo.harness_families import make_wide_battery

    out = []
    for name, p in make_wide_battery():
        p.tag = name
        if p.dim in dims and int(name.rsplit("_i", 1)[1]) in instances:
            out.append(p)
    return out


class Task:
    """Box [0,1]^d view of a family with noise; batch evaluation."""

    def __init__(self, p, rho, kind, seed):
        self.p, self.d, self.kind = p, p.dim, kind
        self.lo, self.w = p.box[:, 0].copy(), p.box[:, 1] - p.box[:, 0]
        key = zlib.crc32(p.tag.encode())
        u = np.random.default_rng([key, 7]).random((512, self.d))
        q = np.percentile(self.true(u), [25, 75])
        self.scale = max(q[1] - q[0], 1e-12)
        self.sd = rho * self.scale
        self.rng = np.random.default_rng([key, seed, 11])

    def true(self, U):
        return np.array([self.p.eval(self.lo + self.w * u) for u in np.atleast_2d(U)]) - self.p.f_opt

    def __call__(self, U):
        y = self.true(U)
        n = len(y)
        if self.kind == "gauss":
            e = self.rng.standard_normal(n)
        elif self.kind == "t2":  # heavy tails, infinite variance
            e = self.rng.standard_t(2, n)
        elif self.kind == "outlier":  # 10 % one-sided gross errors
            e = self.rng.standard_normal(n) + (self.rng.random(n) < 0.1) * self.rng.exponential(20.0, n)
        return y + self.sd * e

    def score(self, x):
        r = self.true(np.clip(x, 0, 1))[0] / self.scale
        return float(np.clip(np.log10(max(r, 1e-99)), -8, 1))


def run(job):
    p, rho, kind, seed, method, mult = job
    import methods

    t = Task(p, rho, kind, seed)
    budget = mult * t.d
    m = methods.make(method, t.d, budget, zlib.crc32(f"{p.tag}{seed}".encode()))
    if hasattr(m, "unit"):  # oracle help for solvers that need the noise scale
        m.unit, m.noisy = (t.sd or t.scale), rho > 0
    marks = [int(round(c * budget)) for c in CHECK]
    n, out, t0 = 0, [], time.perf_counter()
    while n < budget:
        U = np.clip(np.atleast_2d(m.ask()), 0, 1)[: budget - n]
        m.tell(U, t(U))
        n += len(U)
        while marks and n >= marks[0]:
            out.append(t.score(m.recommend()))
            marks.pop(0)
    res = dict(
        problem=p.tag, d=t.d, rho=rho, kind=kind, seed=seed, method=method, score=out, sec=time.perf_counter() - t0
    )
    if getattr(m, "trace", None):
        res["trace"] = [[round(float(v), 4) for v in row] for row in m.trace]
    return res


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--methods", default="cma,quad")
    a.add_argument("--dims", default="2,5,10")
    a.add_argument("--instances", default="0")
    a.add_argument("--rho", default="0.01,0.1,0.5")
    a.add_argument("--kind", default="gauss")
    a.add_argument("--seeds", type=int, default=3)
    a.add_argument("--seed0", type=int, default=0)
    a.add_argument("--mult", type=int, default=100)
    a.add_argument("--jobs", type=int, default=6)
    a.add_argument("--out")
    a.add_argument("--per-family", action="store_true")
    o = a.parse_args()
    ints = lambda s: [int(v) for v in s.split(",")]
    P = problems(ints(o.dims), ints(o.instances))
    M = o.methods.split(",")
    jobs = [
        (p, float(r), k, s, m, o.mult)
        for p in P
        for r in o.rho.split(",")
        for k in o.kind.split(",")
        for s in range(o.seed0, o.seed0 + o.seeds)
        for m in M
    ]
    with ProcessPoolExecutor(o.jobs) as ex:
        R = list(ex.map(run, jobs, chunksize=2))
    if o.out:
        json.dump(R, open(o.out, "w"))
    report(R, M, o.per_family)


def report(R, M, per_family=False):
    def col(sel, m, i=-1):
        g = {}
        for r in R:
            if r["method"] == m and sel(r):
                g.setdefault(r["problem"], []).append(r["score"][i])
        return np.mean([np.mean(v) for v in g.values()])

    print(f"{'cell (mean log10 regret, final)':34s}" + "".join(f"{m:>11s}" for m in M))

    def line(name, sel):
        v = [col(sel, m) for m in M]
        b = min(v)
        print(f"{name:34s}" + "".join(f"{x:>10.2f}{'*' if x == b else ' '}" for x in v))

    for k in sorted({r["kind"] for r in R}):
        for rho in sorted({r["rho"] for r in R}):
            for d in sorted({r["d"] for r in R}):
                line(f"{k} rho={rho} d={d}", lambda r: (r["kind"], r["rho"], r["d"]) == (k, rho, d))
    line("ALL", lambda r: True)
    for i, c in enumerate(CHECK[:-1]):
        print(f"{'ALL at ' + str(c) + ' budget':34s}" + "".join(f"{col(lambda r: True, m, i):>10.2f} " for m in M))
    print(f"{'sec/run':34s}" + "".join(f"{np.mean([r['sec'] for r in R if r['method'] == m]):>10.2f} " for m in M))
    base = {(r["problem"], r["rho"], r["kind"], r["seed"]): r["score"][-1] for r in R if r["method"] == M[0]}
    for m in M[1:]:  # paired over problems: final delta to the first method
        g = {}
        for r in R:
            if r["method"] == m:
                key = (r["problem"], r["rho"], r["kind"], r["seed"])
                g.setdefault((r["rho"] > 0.05, r["problem"]), []).append(r["score"][-1] - base[key])
        for noisy in sorted({k[0] for k in g}):
            v = np.array([np.mean(x) for k, x in g.items() if k[0] == noisy])
            print(
                f"  {m} - {M[0]}, rho {'>' if noisy else '<'} 0.05: {v.mean():+.2f} +- {v.std(ddof=1) / len(v) ** 0.5:.2f}"
                f"  better on {np.mean(v < 0):.0%} of {len(v)} problems"
            )
    if per_family:
        for f in sorted({r["problem"].rsplit("_d", 1)[0] for r in R}):
            line("  " + f[:32], lambda r: r["problem"].rsplit("_d", 1)[0] == f)


if __name__ == "__main__":
    main()
