import numpy as np
import pytest

from scripts import margin_certificate as MC


def _phi_from_g(gs):
    """phi of shape (M, Q, 2) with |phi_0| - |phi_1| = g for each (context, query)."""
    g = np.asarray(gs, dtype=float)             # (M, Q)
    phi = np.zeros(g.shape + (2,))
    phi[..., 0] = np.where(g > 0, g, 0) + 5.0
    phi[..., 1] = np.where(g < 0, -g, 0) + 5.0
    return phi


def test_plug_in_bound_and_test_reversals_by_hand():
    g = np.array([1, 1, 1, 1, 2, -1, 1, 1, 0, 1])[:, None]
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    assert c["b"][0, 0] == pytest.approx(0.2 / (0.2 + 1.2 ** 2))
    assert c["f"][0, 0] == pytest.approx(1 / 5)          # the tie at m = 8 is not a reversal
    assert c["test_ties"][0, 0] == 1
    assert c["all_same"][0, 0] and not c["excluded"][0, 0]


def test_zero_mean_cells_are_excluded():
    g = np.array([1, -1, 1, -1, 0, 1, 1, 1, 1, 1])[:, None]
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    assert c["excluded"][0, 0] and c["f"][0, 0] == 0


def test_kendall_on_the_test_contexts_and_its_bound():
    g = np.array([1, 2, 1, 2, 1, 1, 1, 1, -1, -1])[:, None]
    phi = _phi_from_g(g)
    c = MC.cells(phi, MC.CAL, MC.TEST)
    k_hat, k = MC.kendall_pair(phi, c, MC.TEST)
    assert k[0] == pytest.approx(3 * 2 / 10)             # 3 positive, 2 negative test contexts
    p = min(c["b"][0, 0], 0.5)
    assert k_hat[0] == pytest.approx(2 * p * (1 - p))


def _pool(b, f, shapley="exact"):
    n = len(b)
    return {"b": np.asarray(b, float), "f": np.asarray(f, float), "all_same": np.ones(n, bool),
            "in_top": np.ones(n, bool), "k_hat": np.full(3, 0.2), "k": np.full(3, 0.1), "shapley": shapley}


def test_binning_by_the_plug_in_bound_rejects_even_where_cantelli_holds():
    # Measured 2026-11-18, before any real data: Gaussian g with Delta = sigma = 1, so the true
    # reversal probability 0.16 is below the Cantelli bound 0.5. Binning by b_hat from 5 contexts
    # gathers the cells whose variance was underestimated, and the lowest bin exceeds the
    # tolerance; the unbinned means do not. A1 as registered therefore tests the plug-in
    # estimator, not Theorem A.
    rng = np.random.default_rng(0)
    g = rng.normal(1.0, 1.0, size=(10, 20000))
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    b, f = c["b"].ravel(), c["f"].ravel()
    res = MC.evaluate({1: _pool(b, f)}, 5)
    assert not res["A1"]["holds"] and res["A1"]["datasets"][1]["max_excess"] > 2 * MC.TOLERANCE
    assert f.mean() < b.mean()


def test_kendall_bound_caps_p_at_one_half():
    g = np.array([1, -1, 1, -1, 2, 1, 1, 1, 1, 1])[:, None]     # b_hat > 1/2
    phi = _phi_from_g(g)
    c = MC.cells(phi, MC.CAL, MC.TEST)
    assert c["b"][0, 0] > 0.5
    k_hat, _ = MC.kendall_pair(phi, c, MC.TEST)
    assert k_hat[0] == pytest.approx(0.5)


def test_a1_fails_when_calibration_looks_certain_but_test_reverses():
    res = MC.evaluate({1: _pool(np.zeros(100), np.full(100, 0.4))}, 5)
    assert not res["A1"]["holds"] and res["A1"]["datasets"][1]["max_excess"] == pytest.approx(0.4)


def test_a4_compares_means():
    res = MC.evaluate({1: _pool(np.zeros(10), np.zeros(10))}, 5)
    assert res["A4"]["datasets"][1]["passes"]
    P = _pool(np.zeros(10), np.zeros(10)); P["k"] = np.full(3, 0.3)
    assert not MC.evaluate({1: P}, 5)["A4"]["datasets"][1]["passes"]


def test_collect_counts_excluded_cells_and_skips_explainer_chunks(monkeypatch):
    g = np.array([[1, 1], [-1, 1], [1, 1], [-1, 1], [0, 2], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]])
    phi = _phi_from_g(g)                                  # query 0 has Delta_hat = 0
    metas = {"size-0.50": {"kind": "size", "shapley": "exact"}, "explainer": {"kind": "explainer", "shapley": "exact"}}
    monkeypatch.setattr(MC, "discover", lambda root: [(37, 11, "size-0.50"), (37, 11, "explainer")])
    monkeypatch.setattr(MC, "read_chunk", lambda root, did, seed, cond: (metas[cond], []))
    monkeypatch.setattr(MC, "_context_explanations", lambda meta, records, where: (phi, None))
    monkeypatch.setattr(MC, "_where", lambda meta: "x")
    pooled, counts = MC.collect("r", MC.CAL, MC.TEST)
    assert counts[37] == {"chunks": 1, "cells": 1, "excluded": 1, "test_ties": 0, "queries": 2}
    assert pooled[37]["b"].size == 1
