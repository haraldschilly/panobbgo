# Copyright 2026 Harald Schilly <harald.schilly@gmail.com>
# ruff: noqa: E731
"""Structure by evidence: several kernels ("views" of the problem) compete on marginal likelihood.

Views, all on the same points: ``iso`` distance in the ES metric; ``agop`` distance in the metric
M = average gradient outer product of the previous posterior mean (recursive feature machine:
directions f does not depend on shrink away); ``add`` a sum of one-dimensional kernels in the
original coordinates (separability); ``ard`` the diagonal of the AGOP metric in original coordinates.
The posterior means are averaged with weights exp(-nll).
"""

from __future__ import annotations
import numpy as np

ETA = np.logspace(-8, 2, 31)


def m52(r2):
    r = np.sqrt(5 * np.maximum(r2, 0))
    return (1 + r + r * r / 3) * np.exp(-r)


def sq(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None] - 2 * A @ B.T, 0)


class Views:
    def __init__(self, d, views="iso,agop,add", trend=0.0):
        self.d, self.names, self.trend = d, views.split(","), trend
        self.le = {v: 0.0 for v in self.names}  # log length scale relative to the median distance
        self.M = None  # AGOP in original coordinates
        self.score = {v: 0.0 for v in self.names}

    def fit(self, X, y, B):
        """``X`` original coordinates; ``B`` maps x to ES coordinates (z = x B)."""
        self.X, self.B, self.mu, self.sy = X, B, np.median(y), np.std(y) + 1e-300
        t, n, d = (y - self.mu) / self.sy, len(y), self.d
        self.parts, self.post, nll = [], [], []
        for v in self.names:
            L = self.lin(v)
            if L is None:
                continue
            A = X @ L
            D2 = [sq(A[:, [i]], A[:, [i]]) for i in range(d)] if v == "add" else [sq(A, A)]
            s = np.sqrt(np.median(sum(D2)[np.triu_indices(n, 1)]) / len(D2)) + 1e-300
            best = None
            for dl in (-0.4, 0.0, 0.4):
                le = float(np.clip(self.le[v] + dl, -2.5, 4.0))
                ell = s * np.exp(le)
                K = sum(m52(D / ell**2) for D in D2) / len(D2)
                w, V = np.linalg.eigh(K)
                a = (V.T @ t) ** 2
                Dg = np.maximum(w, 0)[None] + ETA[:, None] + 1e-10
                q = 0.5 * n * np.log((a / Dg).sum(1) / n) + 0.5 * np.log(Dg).sum(1) + 0.5 * (le / 1.5) ** 2
                i = int(np.argmin(q))
                if best is None or q[i] < best[0]:
                    best = (q[i], le, ell, V @ ((V.T @ t) / Dg[i]), (a / Dg[i]).sum() / n * ETA[i])
                    post = (V, Dg[i], (a / Dg[i]).sum() / n)
            self.le[v] = best[1]
            self.parts.append((v, L, best[2], best[3], best[4]))
            nll.append(best[0])
            self.post.append(post)
        nll = np.array(nll)
        self.w = np.exp(-(nll - nll.min()))
        self.w /= self.w.sum()
        for (v, *_), w in zip(self.parts, self.w):
            self.score[v] += w
        self.noise = np.sqrt(sum(w * p[4] for w, p in zip(self.w, self.parts))) * self.sy
        if "agop" in self.names or "ard" in self.names:
            self.agop()
        return self

    def lin(self, v):
        if v == "iso":
            return self.B
        sd = self.X.std(0) + 1e-300
        if v == "add":
            return np.diag(1 / sd)
        if self.M is None:  # no gradient estimate before the first fit
            return self.B if self.names[0] == v else None
        M = np.diag(np.diag(self.M)) if v == "ard" else self.M
        w, V = np.linalg.eigh(M)
        w = np.maximum(w, 0)
        w = np.sqrt(w + 1e-12 * w.max()) if w.max() > 0 else w + 1  # M^(1/2) as metric (RFM's damping)
        return V * np.sqrt(w)

    def agop(self):
        G = np.zeros((len(self.X), self.d))
        for (v, L, ell, al, _), w in zip(self.parts, self.w):
            if w < 1e-3:
                continue
            A = self.X @ L
            c = -(5.0 / 3.0)
            if v == "add":
                for i in range(self.d):
                    D = (A[:, [i]] - A[:, i][None]) / ell
                    r = np.sqrt(5) * np.abs(D)
                    G[:, i] += w * ((c * (1 + r) * np.exp(-r) * D) @ al) / ell * L[i, i] / self.d
            else:
                r = np.sqrt(5 * sq(A, A)) / ell
                F = c * (1 + r) * np.exp(-r) * al[None]
                G += w * ((F.sum(1)[:, None] * A - F @ A) / ell**2) @ L.T
        M = G.T @ G / len(G)
        self.M = M / (np.trace(M) + 1e-300)

    def __call__(self, X):
        out = 0.0
        for (v, L, ell, al, _), w in zip(self.parts, self.w):
            if w < 1e-6:
                continue
            A, C = X @ L, self.X @ L
            if v == "add":
                K = sum(m52(sq(A[:, [i]], C[:, [i]]) / ell**2) for i in range(self.d)) / self.d
            else:
                K = m52(sq(A, C) / ell**2)
            out = out + w * (K @ al)
        return self.mu + self.sy * out

    def sample(self, X, k, rng):
        """``k`` joint posterior draws of the noise-free f at ``X``, shape (k, len(X)); views drawn by weight."""
        out = []
        for (v, L, ell, al, _), (V, Dg, s2), c in zip(self.parts, self.post, rng.multinomial(k, self.w)):
            if c == 0:
                continue
            A, C = X @ L, self.X @ L
            if v == "add":
                kern = lambda P, Q: sum(m52(sq(P[:, [i]], Q[:, [i]]) / ell**2) for i in range(self.d)) / self.d
            else:
                kern = lambda P, Q: m52(sq(P, Q) / ell**2)
            K = kern(A, C)
            H = K @ V / np.sqrt(Dg)
            w, E = np.linalg.eigh(s2 * (kern(A, A) - H @ H.T))
            out.append(K @ al + (rng.standard_normal((c, len(X))) * np.sqrt(np.maximum(w, 0))) @ E.T)
        return self.mu + self.sy * np.vstack(out)
