# Copyright 2026 Harald Schilly <harald.schilly@gmail.com>
# ruff: noqa: E731, E741
"""Ask/tell methods on [0,1]^d for the noisy lab: baselines, the rejected first ideas (``zoom``, ``read_*``), ``den``."""

from __future__ import annotations
import numpy as np


def make(name, d, budget, seed):
    base, _, opt = name.partition(":")
    kw = {}
    for kv in filter(None, opt.split(";")):
        k, v = kv.split("=")
        kw[k] = float(v)
    return REG[base](d, budget, seed, **kw)


class Cma:
    """pycma, restarts with doubled population; recommends the distribution mean."""

    def __init__(self, d, budget, seed, pop=1, nh=0):
        import cma

        self.cma, self.d, self.budget, self.seed = cma, d, budget, seed
        self.pop, self.k, self.done = int(pop * (4 + 3 * np.log(d))), 0, []
        self._start()

    def _start(self):
        rng = np.random.default_rng([self.seed, self.k])
        x0 = np.full(self.d, 0.5) if self.k == 0 else rng.random(self.d)
        self.es = self.cma.CMAEvolutionStrategy(
            x0, 0.25, dict(bounds=[0, 1], seed=int(rng.integers(1, 2**31)), popsize=self.pop, verbose=-9)
        )
        self.last = []
        self.k += 1

    def ask(self):
        self.U = self.es.ask()
        return np.array(self.U)

    def tell(self, U, y):
        if len(y) < len(self.U):
            return
        self.es.tell(self.U, list(y))
        self.last = (self.last + [np.median(y)])[-10:]
        if self.es.stop():
            self.done.append((np.mean(self.last), self.mean()))
            self.pop *= 2
            self._start()

    def mean(self):
        return np.clip(np.asarray(self.es.result.xfavorite), 0, 1)

    def recommend(self):
        c = self.done + ([(np.mean(self.last), self.mean())] if self.last else [])
        return min(c, key=lambda t: t[0])[1] if c else self.mean()


class Lra:
    """LRA-CMA-ES (Nomura et al. 2023): learning-rate adaptation for noise/multimodality."""

    def __init__(self, d, budget, seed):
        from cmaes import CMA

        self.es = CMA(
            mean=np.full(d, 0.5), sigma=0.25, bounds=np.array([[0.0, 1.0]] * d), seed=seed % 2**31, lr_adapt=True
        )

    def ask(self):
        self.U = np.array([self.es.ask() for _ in range(self.es.population_size)])
        return self.U

    def tell(self, U, y):
        if len(y) == len(self.U):
            self.es.tell(list(zip(U, y)))

    def recommend(self):
        return np.clip(self.es.mean, 0, 1)


class Ng:
    def __init__(self, d, budget, seed, which="TBPSA"):
        import nevergrad as ng

        par = ng.p.Array(init=np.full(d, 0.5)).set_bounds(0, 1)
        par.random_state.seed(seed % 2**31)
        par.function.deterministic = False
        self.o = ng.optimizers.registry[which](parametrization=par, budget=budget, num_workers=1)

    def ask(self):
        self.c = self.o.ask()
        return self.c.value

    def tell(self, U, y):
        self.o.tell(self.c, float(y[0]))

    def recommend(self):
        return np.clip(self.o.provide_recommendation().value, 0, 1)


# --- ours --------------------------------------------------------------------


def feats(Z):
    n, d = Z.shape
    i, j = np.triu_indices(d, 1)
    return np.hstack([np.ones((n, 1)), Z, 0.5 * Z * Z, Z[:, i] * Z[:, j]])


def unpack(c, d):
    i, j = np.triu_indices(d, 1)
    H = np.diag(c[1 + d : 1 + 2 * d]).astype(float)
    H[i, j] = H[j, i] = c[1 + 2 * d :]
    return c[0], c[1 : 1 + d], H


class Quad:
    """A quadratic ``c + g.(x-m) + (x-m).H.(x-m)/2`` in the original coordinates."""

    def __init__(self, m, c, g, H):
        self.m, self.c, self.g, self.H = m, c, g, H

    def __call__(self, X):
        s = X - self.m
        return self.c + s @ self.g + 0.5 * np.einsum("ij,jk,ik->i", s, self.H, s)


def argmin_region(q, m, T, box=True, iters=300):
    """Minimiser of q over {m + T z : |z| <= 1} and the box, projected gradient in z from a few starts."""
    d = len(m)
    g = T.T @ (q.g + q.H @ (m - q.m))
    H = T.T @ q.H @ T
    w, V = np.linalg.eigh(H)
    gv = V.T @ g
    # exact ball-constrained solution (secular equation)
    lo, hi = max(0.0, -w[0]) + 1e-14, max(0.0, -w[0]) + np.linalg.norm(gv) + 1e-12
    nz = lambda mu: np.linalg.norm(gv / (w + mu + 1e-300))
    if w[0] > 0 and nz(0.0) <= 1:
        z = -gv / w
    else:
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if nz(mid) > 1 else (lo, mid)
        z = -gv / (w + hi + 1e-300)
    z = V @ z
    x = m + T @ z
    if np.all((x >= 0) & (x <= 1)):
        return x
    # box active: projected gradient in x with the metric T T'
    from scipy.optimize import minimize

    f = lambda s: (q.g @ (m + s - q.m) + 0.5 * (m + s - q.m) @ q.H @ (m + s - q.m), q.g + q.H @ (m + s - q.m))
    r = np.linalg.norm(T, axis=1)
    b = [(max(-a, -t), min(a, 1 - t)) for a, t in zip(r, m)]
    b = [(min(l, 0), max(h, 0)) for l, h in b]
    best = min(
        (
            minimize(f, np.clip(s0, [l for l, _ in b], [h for _, h in b]), jac=True, method="L-BFGS-B", bounds=b)
            for s0 in (np.zeros(d), x - m)
        ),
        key=lambda o: o.fun,
    )
    return np.clip(m + best.x, 0, 1)


LAM = np.logspace(-6, 4, 21)


def correct(X, y, w, m, T, parent):
    """Posterior mean of parent + ridge correction on the region, ridge by marginal likelihood.

    Returns (Quad, s2, dof, gain): ``gain`` is the log evidence over keeping the parent.
    """
    d = X.shape[1]
    Ti = np.linalg.inv(T)
    Z = (X - m) @ Ti.T
    r = y - (parent(X) if parent is not None else 0)
    sw = np.sqrt(w)
    A, b = feats(Z) * sw[:, None], r * sw
    n = w.sum()
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    ub = U.T @ b
    rest = max(b @ b - ub @ ub, 0.0)
    best = None
    for lam in LAM:
        k = s * s / lam
        q = rest + np.sum(ub * ub / (1 + k))
        ev = -0.5 * np.sum(np.log1p(k)) - 0.5 * n * np.log(q / n + 1e-300)
        if best is None or ev > best[0]:
            best = (ev, lam, q / n)
    null = -0.5 * n * np.log(b @ b / n + 1e-300)
    ev, lam, s2 = best
    if parent is not None and ev < null + 1.0:
        return parent, b @ b / n, 0.0, 0.0
    c = Vt.T @ (ub * s / (s * s + lam))
    dof = np.sum(s * s / (s * s + lam))
    res = b - A @ c
    s2 = res @ res / max(n - dof, 0.15 * n)
    c0, g, H = unpack(c, d)
    g, H = Ti.T @ g, Ti.T @ H @ Ti
    if parent is not None:
        dm = m - parent.m
        c0 += parent.c + parent.g @ dm + 0.5 * dm @ parent.H @ dm
        g = g + parent.g + parent.H @ dm
        H = H + parent.H
    return Quad(m, c0, g, 0.5 * (H + H.T)), s2, dof, ev - null


class Zoom:
    """Zoom regression: a cascade of quadratics from the whole box to a local region, rebuilt from all data.

    A level is its parent plus a correction whose size the evidence picks, so a level without
    significant bias keeps the parent's (lower-variance) model.  It zooms in only while the
    model's signal over the region is resolved against the noise (F statistic above ``t2``).
    """

    def __init__(self, d, budget, seed, t2=12.0, shrink=0.6, asp=3.0, fill=1.5, n0=2.0, deep=0.0):
        self.d, self.budget, self.rng = d, budget, np.random.default_rng(seed)
        self.t2, self.shrink, self.asp, self.fill, self.deep = t2, shrink, asp, fill, deep
        self.p = (d + 1) * (d + 2) // 2
        self.X, self.y = np.zeros((0, d)), np.zeros(0)
        self.n0 = int(min(max(n0 * self.p, 4 * d), 0.3 * budget))
        self.b = max(2, d)

    def ask(self):
        from scipy.stats import qmc

        if len(self.y) == 0:
            return qmc.LatinHypercube(self.d, rng=self.rng).random(self.n0)
        if self.cas is None:
            self.cascade()
        m, T = self.reg
        z = self.rng.standard_normal((self.b, self.d))
        z /= np.linalg.norm(z, axis=1, keepdims=True)
        z *= self.rng.random((self.b, 1)) ** (1 / (self.d + 2))
        U = m + z @ T.T
        U = np.abs(U)
        U = 1 - np.abs(1 - U)
        return np.clip(U, 0, 1)

    def tell(self, U, y):
        self.X, self.y = np.vstack([self.X, U]), np.concatenate([self.y, y])
        self.cas = None

    def recommend(self):
        if self.cas is None:
            self.cascade()
        return self.x

    def cascade(self):
        d, X, y = self.d, self.X, self.y
        m, T = np.full(d, 0.5), np.eye(d) * 0.5 * np.sqrt(d)
        w = np.ones(len(y))
        yy = y - y.mean()
        q, s2, dof, _ = correct(X, yy, w, m, T, None)
        x = argmin_region(q, m, T)
        moved = 0
        self.x, n = x, float(len(y))
        self.trace = []
        for lev in range(80):
            z = np.linalg.norm((X - m) @ np.linalg.inv(T).T, axis=1)
            ins = z <= 1.3
            sig = np.var(q(X[ins])) if ins.sum() > 2 else 0.0
            F = sig * n / (s2 * min(self.p, max(dof, d + 1)) + 1e-300)
            self.trace.append((n, np.sqrt(s2), F))
            if F < self.t2:
                break
            zx = np.linalg.norm(np.linalg.solve(T, x - m))
            if zx > 0.7 and moved < 3:
                h, moved = 1.0, moved + 1
            else:
                h, moved = self.shrink, 0
            T2 = self.reshape(q, T, s2, n) * h
            zz = np.linalg.norm((X - x) @ np.linalg.inv(T2).T, axis=1)
            w = np.clip(1.5 - zz / 1.5, 0, 1)
            n2 = w.sum()
            m, T = x, T2
            if n2 < self.fill * self.p * 0.67 and n2 < self.fill * self.p:
                break
            n = n2
            q, s2, dof, gain = correct(X[w > 0], yy[w > 0], w[w > 0], m, T, q)
            x = argmin_region(q, m, T)
            self.x = x
        self.reg, self.cas = (m, T), True

    def reshape(self, q, T, s2, n):
        """Region shape from the model's curvature in the current region's coordinates, aspect-limited."""
        H = T.T @ q.H @ T
        w, V = np.linalg.eigh(0.5 * (H + H.T))
        a = np.abs(w) + 4 * np.sqrt(s2 / n) + 1e-300
        r = a**-0.5
        r = r / np.exp(np.mean(np.log(r)))
        r = np.clip(r, 1 / self.asp, self.asp)
        r /= np.exp(np.mean(np.log(r)))
        return T @ V @ np.diag(r) @ V.T


REG = {
    "cma": Cma,
    "lra": Lra,
    "tbpsa": Ng,
    "zoom": Zoom,
    "ngopt": lambda d, b, s: Ng(d, b, s, "NGOpt"),
    "oneplus": lambda d, b, s: Ng(d, b, s, "OptimisticNoisyOnePlusOne"),
    "quad": lambda d, b, s: Zoom(d, b, s, t2=1e99),
}


class Read:
    """Any CMA-type sampler, but the recommendation is read from the whole archive.

    Cascade of evidence-corrected quadratics in the sampler's final metric, from the
    widest scale to ``c_min`` sigmas, centred on the sampler's mean; the result is the
    model's minimiser in the last region.
    """

    def __init__(self, d, budget, seed, base="lra", c0=12.0, c1=2.0, step=0.6, reg=1.0, trust=1.0):
        self.s, self.d = REG[base](d, budget, seed), d
        self.c0, self.c1, self.step, self.trust = c0, c1, step, trust
        self.p = (d + 1) * (d + 2) // 2
        self.X, self.y = np.zeros((0, d)), np.zeros(0)

    def ask(self):
        return self.s.ask()

    def tell(self, U, y):
        self.X, self.y = np.vstack([self.X, U]), np.concatenate([self.y, y])
        self.s.tell(U, y)

    def recommend(self):
        m0 = self.s.recommend()
        es = self.s.es
        if hasattr(es, "_C"):
            C = es._sigma**2 * es._C
        else:
            C = es.sigma**2 * np.outer(es.sigma_vec.scaling, es.sigma_vec.scaling) * es.C
        w, V = np.linalg.eigh(0.5 * (C + C.T))
        T1 = V @ np.diag(np.sqrt(np.maximum(w, 1e-30))) * np.sqrt(self.d)
        yy, x, q, m = self.y - np.median(self.y), m0, None, m0
        c = self.c0
        while c >= self.c1:
            T = T1 * c
            z = np.linalg.norm((self.X - m) @ np.linalg.inv(T).T, axis=1)
            w = np.clip(1.5 - z / 1.0, 0, 1)
            if (w > 0).sum() >= 1.2 * self.p:
                q, s2, dof, _ = correct(self.X[w > 0], yy[w > 0], w[w > 0], m, T, q)
                x = argmin_region(q, m0, T1 * self.trust * min(c, 2 * self.c1))
            c *= self.step
        return x


for _b in ("cma", "lra"):
    REG["read_" + _b] = (lambda b: lambda d, n, s, **k: Read(d, n, s, base=b, **k))(_b)


VIEWS = ["", "iso", "iso,agop", "iso,add", "iso,agop,add", "agop", "iso,agop,add,ard"]


class Smoother:
    """GP posterior mean in a given metric, hyperparameters by marginal likelihood on a moving grid.

    Kernel: matern-5/2 on |dz| / ell  +  linear and quadratic trend (wide ridge), plus white noise.
    The noise ratio is profiled through one eigendecomposition per length scale.
    """

    def __init__(self, d, trend=1.0):
        self.d, self.ell, self.trend = d, 3.0 * np.sqrt(d), trend
        self.etas = np.logspace(-8, 2, 41)

    def kern(self, A, B, ell):
        r2 = np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0)
        r = np.sqrt(5 * r2) / ell
        K = (1 + r + r * r / 3) * np.exp(-r)
        if self.trend:
            K = K + self.trend * (1 + A @ B.T / ell**2) ** 2
        return K

    def fit(self, Z, y):
        self.Z, self.mu = Z, np.median(y)
        self.sy = np.std(y) + 1e-300
        t = (y - self.mu) / self.sy
        n, best = len(y), None
        for ell in self.ell * np.array([0.6, 1.0, 1.6]):
            w, V = np.linalg.eigh(self.kern(Z, Z, ell))
            w = np.maximum(w, 0)
            a = (V.T @ t) ** 2
            D = w[None] + self.etas[:, None] + 1e-10
            nll = 0.5 * n * np.log((a / D).sum(1) / n) + 0.5 * np.log(D).sum(1)
            nll = nll + 0.5 * (np.log(ell / (3 * np.sqrt(self.d))) / 1.5) ** 2
            i = int(np.argmin(nll))
            if best is None or nll[i] < best[0]:
                best = (nll[i], ell, i, V @ ((V.T @ t) / D[i]), (a / D[i]).sum() / n)
        _, ell, i, self.al, s2 = best
        self.ell = float(np.clip(ell, 0.5 * np.sqrt(self.d), 50 * np.sqrt(self.d)))
        self.ell_used, self.noise = ell, np.sqrt(s2 * self.etas[i]) * self.sy
        return self

    def __call__(self, Z):
        return self.mu + self.sy * self.kern(Z, self.Z, self.ell_used) @ self.al


class Den:
    """CMA-ES whose offspring are ranked by the archive's GP posterior mean instead of their noisy value.

    off=1: control, the same ES on the raw values.  virt=k: the ES is updated with k*lambda
    offspring scored by the model, of which only lambda are evaluated (pick: how many of those
    are the model's best of the batch rather than random, as a share).  rec=1: recommend the
    posterior-mean minimiser among ES samples and archive points near the mean.
    """

    def __init__(
        self,
        d,
        budget,
        seed,
        lra=0,
        pop=1,
        nmax=250,
        rmax=12.0,
        trend=0.0,
        restart=1,
        off=0,
        virt=1,
        pick=0.0,
        rec=0,
        ev=1.0,
        vw=0,
        wide=1.0,
        rob=0,
        keep=0,
        eta=0.0,
        what=0,
        rmin=0.0,
        tr=0,
    ):
        from cmaes import CMA

        self.d, self.nmax, self.rmax, self.k = d, int(nmax), rmax, 0
        self.seed, self.restart, self.off, self.virt, self.pick, self.rec = seed, restart, off, int(virt), pick, rec
        self.mk = lambda m, pop: CMA(
            mean=m,
            sigma=0.25,
            bounds=np.array([[0.0, 1.0]] * d),
            seed=(seed + 7919 * self.k) % 2**31,
            lr_adapt=bool(lra),
            population_size=pop * self.virt,
        )
        self.pop = int(pop * (4 + 3 * np.log(d)))
        self.ev, self.wide, self.share, self.rob, self.keep = ev, wide, 0.0, int(rob), keep
        self.es, self.sm = self.mk(np.full(d, 0.5), self.pop), Smoother(d, trend)
        self.vw = None
        if vw:
            from views import Views

            self.vw = Views(d, VIEWS[int(vw)])
        self.X, self.y = np.zeros((0, d)), np.zeros(0)
        self.done, self.first = [], True
        self.rng = np.random.default_rng([seed, 99])
        self.eta, self.what, self.rmin, self.tr = eta, int(what), rmin, tr
        self.trace, self.more = [], False  # (evaluations, evaluated in this generation / lambda, r, noise share)
        self.rrng = np.random.default_rng([seed, 98])

    def ask(self):
        if self.more:  # same generation, next batch of its offspring
            self.more = False
            U = self.V[self.nv : self.nv + self.ne]
            return np.clip(U, 0, 1)
        self.V = np.array([self.es.ask() for _ in range(self.es.population_size)])
        self.nv = 0
        ne = max(2, int(round(self.ev * self.pop)))
        idx = np.arange(ne)
        nb = int(round(self.pick * ne))
        if nb and len(self.y) > 2 * ne:
            f = self.model()(self.V)
            best = np.argsort(f)[:nb]
            rest = np.setdiff1d(np.arange(len(self.V)), best)
            idx = np.concatenate([best, self.rng.choice(rest, ne - nb, replace=False)])
        self.ne = ne
        s = 1 + (self.wide - 1) * self.share  # noise wants wide: evaluate beyond the ES's own spread
        U = self.es.mean + s * (self.V[idx] - self.es.mean)
        U = np.abs(U)
        return np.clip(1 - np.abs(1 - U), 0, 1)

    def z(self, X):
        es = self.es
        w, V = np.linalg.eigh(0.5 * (es._C + es._C.T))
        return (X - es._mean) @ V / np.sqrt(np.maximum(w, 1e-300)) / es._sigma

    def model(self, new=0):
        Z = self.z(self.X)
        r = np.linalg.norm(Z, axis=1) / np.sqrt(self.d)
        idx = np.argsort(r, kind="stable")[: self.nmax]
        idx = np.union1d(idx[r[idx] <= self.rmax], np.arange(len(r) - max(new, 2 * self.d + 2), len(r)).clip(0))
        if self.vw is not None:
            es = self.es
            w, V = np.linalg.eigh(0.5 * (es._C + es._C.T))
            B, yy = V / np.sqrt(np.maximum(w, 1e-300)) / es._sigma, self.y[idx].copy()
            if self.rob:  # start from a winsorised sample, so one gross error cannot set the scale
                md = np.median(yy)
                s = 1.4826 * np.median(np.abs(yy - md)) + 1e-300
                yy = np.clip(yy, md - 10 * s, md + 10 * s)
            g = self.vw.fit(self.X[idx], yy, B)
            for _ in range(self.rob):  # Huber: pull outliers to the edge of the model's noise band, refit
                mu = g(self.X[idx])
                r = self.y[idx] - mu
                s = min(1.4826 * np.median(np.abs(r - np.median(r))), g.noise) + 1e-300
                if s < 1e-6 * g.sy or not np.any(np.abs(r) > 2.5 * s):
                    break
                g = self.vw.fit(self.X[idx], mu + np.clip(r, -2.5 * s, 2.5 * s), B)
            f = lambda Z, X: g(X)
            self.noise = g.noise
        else:
            g = self.sm.fit(Z[idx], self.y[idx])
            f = lambda Z, X: g(Z)
            self.noise = g.noise
        return lambda X: f(self.z(X), X)

    def tell(self, U, y):
        self.X, self.y = np.vstack([self.X, U]), np.concatenate([self.y, y])
        if len(y) < self.ne:
            return
        g = None if self.off else self.model(self.nv + len(y))
        f = y if self.off else g(self.V)
        r, self.nv = 1.0, self.nv + len(y)
        if not self.off and (self.eta or self.rmin or self.tr):
            r = self.reliability()
            if r < self.rmin and self.nv + self.ne <= len(self.V):
                self.more = True
                return
            self.trace.append((len(self.y), self.nv / self.ne, r, self.noise**2 / (self.noise**2 + np.var(f) + 1e-300)))
        if self.keep and not self.off:  # ablation: evaluated points keep their noisy value (DTS-CMA-ES style)
            f = np.concatenate([y, f[len(y) :]])
        m0, S0 = self.es._mean.copy(), self.es._sigma**2 * self.es._C
        self.es.tell(list(zip(self.V, f)))
        if self.eta and r < self.eta:
            self.damp(m0, S0, max(r / self.eta, 0.05))
        if not self.off:
            self.share = self.noise**2 / (self.noise**2 + np.var(f) + 1e-300)
        self.level = float(np.median(f))
        if self.restart and self.es.should_stop():
            self.done.append((self.level, self.best()))
            self.k += 1
            self.pop *= 2
            self.es = self.mk(np.random.default_rng([self.seed, self.k]).random(self.d), self.pop)

    def reliability(self, k=64):
        """Share of the ES mean step that the posterior agrees on: |E step|^2 / E |step|^2 over posterior draws."""
        es = self.es
        Z = self.z(self.V)
        Z = Z - Z.mean(0)
        F = self.vw.sample(self.V, k, self.rrng)
        W = es._weights[: es._mu]
        D = np.einsum("j,kjd->kd", W, Z[np.argsort(F, axis=1)[:, : es._mu]])
        a, b = (D.mean(0) ** 2).sum(), (D**2).sum(1).mean()
        return float(np.clip((k * a - b) / ((k - 1) * b + 1e-300), 0, 1))

    def damp(self, m0, S0, e):
        """Take only the share ``e`` of the last update (what: 0 mean and covariance, 1 mean, 2 covariance)."""
        es = self.es
        if self.what != 2:
            es._mean = np.clip(m0 + e * (es._mean - m0), 0, 1)
        if self.what != 1:
            S = S0 + e * (es._sigma**2 * es._C - S0)
            es._sigma = float(np.exp(np.linalg.slogdet(S)[1] / 2 / self.d))
            es._C = S / es._sigma**2
            es._B = es._D = None

    def best(self):
        m = self.es.mean.copy()
        if self.rec and not self.off and len(self.y) > 3 * self.d:
            g = self.model()
            z = np.random.default_rng([self.seed, 5]).standard_normal((200, self.d))
            es = self.es
            w, V = np.linalg.eigh(0.5 * (es._C + es._C.T))
            c = np.vstack([m, np.clip(m + es._sigma * z * np.sqrt(np.maximum(w, 0)) @ V.T, 0, 1)])
            for _ in range(3):  # cross-entropy descent on the posterior mean
                f = g(c)
                e = c[np.argsort(f)[:20]]
                c = np.vstack([e, np.clip(e.mean(0) + 0.7 * (c - c.mean(0)), 0, 1)])
            f = g(c)
            m = c[np.argsort(f)[:5]].mean(0)
        return m

    def recommend(self):
        c = self.done + [(getattr(self, "level", 0.0), self.best())]
        return np.clip(min(c, key=lambda t: t[0])[1], 0, 1)


REG["den"] = Den


class Callback:
    """Adapter: run a callback-style optimizer in a thread behind ask/tell (final recommendation only)."""

    def __init__(self, d, budget, seed):
        import queue
        import threading

        self.d, self.budget, self.seed, self.n = d, budget, seed, 0
        self.q, self.a, self.best = queue.Queue(), queue.Queue(), (np.inf, np.full(d, 0.5))
        self.res = None
        self.th = threading.Thread(target=self._go, daemon=True)

    def f(self, x):
        self.q.put(np.array(x, float).ravel())
        return self.a.get()

    def _go(self):
        try:
            self.res = np.asarray(self.solve(), float).ravel()
        except Exception as e:  # reported, never silent
            print("SOLVER FAILED", type(self).__name__, repr(e)[:300], flush=True)
        self.q.put(None)

    def ask(self):
        if self.th.ident is None:
            self.th.start()
        x = self.q.get()
        if x is None:  # finished early: spend the rest at the answer
            self.over = True
            self.q.put(None)
            return self.res if self.res is not None else self.best[1]
        self.over = False
        return x

    def tell(self, U, y):
        self.n += 1
        if y[0] < self.best[0]:
            self.best = (y[0], U[0])
        if not self.over:
            self.a.put(float(y[0]))

    def recommend(self):
        if self.n < self.budget and self.res is None:
            return self.best[1]
        self.th.join(60)
        return self.res if self.res is not None else self.best[1]


class Bads(Callback):
    """pybads with help: values in units of the true noise sd (its default noise_size = 1), and
    restarts with the left-over budget (even runs polish the best answer, odd ones start at random)."""

    unit, noisy = 1.0, True

    def solve(self):
        import logging
        from pybads import BADS

        logging.disable(logging.CRITICAL)
        d, rng, best, k = self.d, np.random.default_rng(self.seed), None, 0
        while self.budget - self.n > 6 * d + 10 and k < 20:
            x0 = np.full(d, 0.5) if k == 0 else (best[1] if k % 2 == 0 else rng.random(d))
            r = BADS(
                lambda x: self.f(x) / self.unit,
                np.clip(x0, 0.01, 0.99),
                np.zeros(d),
                np.ones(d),
                np.full(d, 0.05),
                np.full(d, 0.95),
                options=dict(
                    uncertainty_handling=self.noisy,
                    max_fun_evals=self.budget - self.n,
                    display="off",
                    random_seed=(self.seed + k) % 2**31,
                ),
            ).optimize()
            c = (float(r["fval"]), np.asarray(r["x"], float).ravel())
            best = c if best is None or c[0] < best[0] else best
            k += 1
        return best[1]


REG["bads"] = Bads


class RbPem(Callback):
    """RB-PEM (Wang & Lu, ICML 2026), the authors' code and settings; recommends its distribution mean.

    Set ``RBPEM_SRC`` to the ``src`` directory of github.com/sichen-wang/Depth-over-Fidelity_ICML2026.
    """

    def solve(self):
        import os
        import sys
        from types import SimpleNamespace

        sys.path.append(os.environ["RBPEM_SRC"])
        from algorithms.berw_es import BerwES2NoiseAdaptiveSelBootstrapWeightsHetero as Opt

        me, d = self, self.d

        class P(SimpleNamespace):
            def __call__(self, x):
                y = me.f(x)
                self.evaluations += 1
                return y

        p = P(
            dimension=d,
            lower_bounds=np.zeros(d),
            upper_bounds=np.ones(d),
            initial_solution=np.full(d, 0.5),
            evaluations=0,
            final_target_hit=False,
        )
        self.opt = Opt(p, self.budget, seed=self.seed % 2**31)
        self.opt.run()
        return self.opt.mean

    def recommend(self):
        if self.n >= self.budget:
            return super().recommend()
        return self.opt.mean.copy()


REG["rbpem"] = RbPem
