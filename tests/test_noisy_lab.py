# -*- coding: utf8 -*-
# Copyright 2026 Harald Schilly <harald.schilly@gmail.com>
"""The noisy lab (``benchmarks/noisy_lab``): the gradient metric, the scoring, one run of the candidate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

LAB = Path(__file__).resolve().parents[1] / "benchmarks" / "noisy_lab"


@pytest.fixture
def lab(monkeypatch):
    monkeypatch.syspath_prepend(str(LAB))  # its scripts import each other as top-level modules
    import lab

    return lab


def test_agop_metric_is_the_gradient_outer_product_of_the_posterior_mean(lab):
    from views import Views

    rng = np.random.default_rng(1)
    X = rng.random((60, 3))
    y = np.sin(3 * X[:, 0]) + 0.3 * X[:, 1] ** 2 + 0.05 * rng.standard_normal(60)
    B = np.linalg.qr(rng.standard_normal((3, 3)))[0] * np.array([1.0, 2.0, 5.0])
    g = Views(3, "iso,agop,add")
    for _ in range(2):  # the second fit also has the agop view in the average
        g.fit(X, y, B)
        g.w = np.full(len(g.w), 1 / len(g.w))  # every view contributes, whatever the evidence says
        g.agop()
        h = 1e-5
        G = np.column_stack([(g(X + h * e) - g(X - h * e)) / (2 * h) for e in np.eye(3)])
        M = G.T @ G
        np.testing.assert_allclose(g.M, M / np.trace(M), atol=1e-6)
    assert len(g.parts) == 3


def test_score_is_the_true_regret_and_the_noise_is_seeded(lab):
    (p,) = [p for p in lab.problems([2], [0]) if p.tag.startswith("ellipsoid_")]
    a, b = (lab.Task(p, 0.5, "gauss", 3) for _ in range(2))
    U = np.random.default_rng(0).random((5, 2))
    ya = a(U)
    np.testing.assert_array_equal(ya, b(U))
    assert np.abs(ya - a.true(U)).max() > 0
    r = a.true(U) / a.scale
    assert a.score(U[0]) == pytest.approx(float(np.clip(np.log10(r[0]), -8, 1)))
    assert (r >= -1e-12).all()


def test_the_candidate_runs_and_repeats(lab):
    pytest.importorskip("cmaes")
    (p,) = [p for p in lab.problems([2], [0]) if p.tag.startswith("ellipsoid_")]
    job = (p, 0.1, "outlier", 0, "den:virt=4;vw=2;rob=3", 30)
    r1, r2 = lab.run(job), lab.run(job)
    assert r1["score"] == r2["score"]
    assert len(r1["score"]) == 3 and np.isfinite(r1["score"]).all()


def test_posterior_draws_have_the_posterior_mean_and_shrink_at_the_data(lab):
    from views import Views

    rng = np.random.default_rng(2)
    X = rng.random((50, 2))
    y = np.sin(4 * X[:, 0]) + X[:, 1] ** 2 + 0.01 * rng.standard_normal(50)
    g = Views(2, "iso").fit(X, y, 4 * np.eye(2))
    near, far = X[:5], 5 + rng.random((5, 2))
    F = g.sample(np.vstack([near, far]), 4000, rng)
    sd = F.std(0)
    np.testing.assert_array_less(np.abs(F.mean(0) - g(np.vstack([near, far]))), 5 * sd / 4000**0.5 + 1e-9)
    assert sd[:5].max() < 0.1 * sd[5:].min()


def test_the_reliability_switches_run_repeat_and_only_record_when_asked(lab):
    pytest.importorskip("cmaes")
    (p,) = [p for p in lab.problems([2], [0]) if p.tag.startswith("ellipsoid_")]
    go = lambda m: lab.run((p, 0.5, "gauss", 0, m, 50))  # noqa: E731
    m = "den:virt=4;vw=1"
    on, again = go(m + ";rmin=0.2;eta=0.3"), go(m + ";rmin=0.2;eta=0.3")
    assert on["score"] == again["score"]
    batches, r = np.array(on["trace"])[:, 1], np.array(on["trace"])[:, 2]
    assert batches.max() > 1 and batches.max() <= 4
    assert ((r >= 0) & (r <= 1)).all()
    assert go(m + ";tr=1")["score"] == go(m)["score"]  # the trace does not change the run
