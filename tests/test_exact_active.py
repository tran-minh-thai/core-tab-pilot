"""The active-feature exact path (src.rq1._exact_phi_active) against the full 2^d enumeration.

A feature whose query value equals its baseline value is a null player of the imputation game, so
its Shapley value is 0 and the other values are those of the game on the remaining features. These
tests check that on a model with interactions, at the edges (no active feature, every feature
active), under any split of the rows into calls, and through run_chunk with decomposition terms; and
that a path which drops a feature that does differ from the baseline is caught.
"""
from __future__ import annotations

import numpy as np
import pytest

from src import rq1 as R
from src.exact_shapley import baseline_values


class Interacting:
    """A binary 'model' with pairwise and three-way interactions, scoring each row on its own."""
    classes_ = np.array([0, 1])

    def __init__(self, d: int, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(size=d)
        self.W = rng.normal(size=(d, d)) / d
        self.calls = []

    def predict_proba(self, Z):
        Z = np.asarray(Z, dtype=float)
        self.calls.append(len(Z))
        s = Z @ self.w + np.einsum("ij,jk,ik->i", Z, self.W, Z) + 0.3 * Z[:, 0] * Z[:, 1] * Z[:, -1]
        p = 1 / (1 + np.exp(-s))
        return np.column_stack([1 - p, p])


def _setup(d=8, n_ctx=60, nq=12, seed=1, categorical=(1, 4, 6)):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_ctx, d))
    for j in categorical:
        X[:, j] = rng.integers(0, 3, size=n_ctx)
    base = baseline_values(X, list(categorical))
    Q = rng.normal(size=(nq, d))
    for j in categorical:                                # queries often take the mode: null players
        Q[:, j] = rng.integers(0, 3, size=nq)
    Q[0] = base                                          # k = 0
    Q[1, list(categorical)] = base[list(categorical)] + 1    # every categorical differs ...
    return X, base, Q


def test_matches_full_enumeration_and_null_players_are_exactly_zero():
    d = 8
    X, base, Q = _setup(d)
    est = Interacting(d)
    phi_full, prob_full = R._exact_phi(est, base, Q)
    phi, prob, ks = R._exact_phi_active(est, base, Q)
    assert np.max(np.abs(phi - phi_full)) < 1e-12
    assert np.max(np.abs(prob - prob_full)) < 1e-15
    null = Q == base[None, :]
    assert null.sum() >= 10 and (~null).sum() >= 10      # both kinds of cell are present
    assert np.all(phi[null] == 0.0)
    assert ks == [int(k) for k in (~null).sum(axis=1)]
    assert ks[0] == 0 and max(ks) <= d


def test_every_feature_active_equals_full():
    d = 6
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, d))
    base = baseline_values(X)
    Q = rng.normal(size=(5, d))                          # numeric means: no query value hits one
    est = Interacting(d, seed=4)
    phi, prob, ks = R._exact_phi_active(est, base, Q)
    assert ks == [d] * 5
    assert np.max(np.abs(phi - R._exact_phi(est, base, Q)[0])) < 1e-12


def test_no_active_feature_gives_zeros_and_f_of_x():
    d = 5
    base = np.arange(d, dtype=float)
    est = Interacting(d)
    phi, prob, ks = R._exact_phi_active(est, base, base[None, :])
    assert ks == [0] and np.all(phi == 0.0)
    assert prob[0] == pytest.approx(est.predict_proba(base[None, :])[0, 1], abs=1e-15)


def test_rows_scored_and_block_split_change_nothing():
    d = 8
    X, base, Q = _setup(d)
    est = Interacting(d)
    phi, prob, ks = R._exact_phi_active(est, base, Q)
    expected_rows = sum(1 << k for k in ks)
    est.calls.clear()
    phi7, prob7, _ = R._exact_phi_active(est, base, Q, block=7)
    assert sum(est.calls) == expected_rows and max(est.calls) <= 7 and len(est.calls) > 1
    # the stand-in's matrix products round differently by call size (last bits only)
    assert np.max(np.abs(phi7 - phi)) < 1e-14 and np.max(np.abs(prob7 - prob)) < 1e-14
    assert expected_rows < len(Q) * 2 ** d               # the point of the path


def test_dropping_an_active_feature_is_caught(monkeypatch):
    """Injected fault: one feature that differs from the baseline is treated as a null player."""
    d = 8
    X, base, Q = _setup(d)
    est = Interacting(d)
    phi_full = R._exact_phi(est, base, Q)[0]
    real = R.active_features
    monkeypatch.setattr(R, "active_features", lambda b, x: real(b, x)[1:])
    with pytest.raises(RuntimeError, match="grand-coalition"):
        R._exact_phi_active(est, base, Q)
    assert phi_full.shape == (len(Q), d)


def test_treating_null_players_as_active_changes_nothing_but_cost():
    """Treating baseline-equal features as active is correct, only dearer: the comparison with the
    full enumeration cannot tell, so the row count is what shows the fault."""
    d = 8
    X, base, Q = _setup(d)
    est = Interacting(d)
    phi, _, ks = R._exact_phi_active(est, base, Q)
    rows_active = sum(1 << k for k in ks)
    import src.rq1 as mod
    orig = mod.active_features
    try:
        mod.active_features = lambda b, x: np.arange(len(b))
        est.calls.clear()
        phi_all, _, ks_all = mod._exact_phi_active(est, base, Q)
    finally:
        mod.active_features = orig
    assert np.max(np.abs(phi_all - phi)) < 1e-12
    assert sum(est.calls) == len(Q) * 2 ** d > rows_active and ks_all != ks


class _Model:
    def __init__(self, d):
        self.d = d

    def fit_estimator(self, X, y):
        est = Interacting(self.d, seed=int(abs(X.sum()) * 1000) % 97)
        return est


def test_run_chunk_active_records_and_decomposition():
    d = 7
    rng = np.random.default_rng(5)
    X = rng.normal(size=(200, d))
    X[:, 2] = rng.integers(0, 3, size=200)
    y = (rng.random(200) < 0.4).astype(int)
    Q = rng.normal(size=(6, d))
    Q[:, 2] = rng.integers(0, 3, size=6)
    cond = R.Condition("size-0.50", "size", 0.5)
    recs = R.run_chunk(cond, X, y, Q, [2], 4, 11, 99, lambda cat: _Model(d), None, "active", True)
    ctx = [r for r in recs if r["record"] == "context"]
    expl = [r for r in recs if r["record"] == "explanation"]
    cross = [r for r in recs if r["record"] == "cross"]
    assert len(ctx) == 4 and len(expl) == 24 and len(cross) == 18
    assert all("k" in r for r in expl)
    phi = {(r["m"], r["query"]): np.array(r["phi"]) for r in expl}
    for r in cross:
        model, basel = R.decompose(phi[(0, r["query"])], phi[(r["m"], r["query"])],
                                   r["phi_m_base0"], r["phi_0_basem"])
        assert np.max(np.abs(model + basel - (phi[(r["m"], r["query"])] - phi[(0, r["query"])]))) < 1e-12
    # the cross term under another baseline uses that baseline's active set: its zeros sit where the
    # query equals baseline 0, not where it equals the context's own baseline
    b0 = np.array(ctx[0]["baseline"])
    for r in cross:
        x = Q[r["query"]]
        assert all(r["phi_m_base0"][j] == 0.0 for j in np.flatnonzero(x == b0))
    # the same chunk through the full path gives the same values
    full = R.run_chunk(cond, X, y, Q, [2], 4, 11, 99, lambda cat: _Model(d), None, True, True)
    for a, b in zip(recs, full):
        assert a["record"] == b["record"]
        for key in ("phi", "phi_m_base0", "phi_0_basem"):
            if key in a:
                assert np.max(np.abs(np.array(a[key]) - np.array(b[key]))) < 1e-12


def test_run_chunk_rejects_unknown_exact_mode():
    with pytest.raises(ValueError):
        R.run_chunk(R.Condition("size-0.50", "size", 0.5), np.zeros((10, 2)), np.zeros(10), np.zeros((1, 2)),
                    [], 1, 1, 1, lambda c: _Model(2), None, "approx")


def test_runner_plan_and_root_for_exact_active():
    from scripts.run_rq1 import build_plan, root_dir
    ds = [{"id": 31, "d": 20}, {"id": 29, "d": 14}]
    names = {c.name for _, _, c in build_plan(ds, [11], exact_all=True)}
    assert "explainer" not in names and len(names) == 5
    assert "explainer" in {c.name for _, _, c in build_plan(ds, [11])}
    assert root_dir(10, 30, "tabpfn", tag="exact") == "results/rq1_M10_nq30_exact"


def test_row_count_of_the_check_equals_the_rows_scored():
    from scripts.exact_active_check import rows_needed
    d = 8
    X, base, Q = _setup(d)
    Z, active = R.active_coalition_rows(base, Q)
    assert rows_needed(base, Q) == len(Z) == sum(1 << len(a) for a in active)
