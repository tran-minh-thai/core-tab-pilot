"""Batched exact Shapley values: checked against definitions and against the official path."""
from __future__ import annotations
import numpy as np
import pytest

from src.exact_shapley import coalition_masks, exact_shapley_values


def test_linear_model_matches_closed_form():
    """For f(z) = w.z + c with baseline b, phi_i = w_i (x_i - b_i) exactly."""
    rng = np.random.default_rng(0)
    bg, q, w = rng.normal(size=(50, 6)), rng.normal(size=(4, 6)), rng.normal(size=6)
    phi = exact_shapley_values(lambda Z: Z @ w + 0.3, bg, q)
    assert np.allclose(phi, w * (q - bg.mean(axis=0)), atol=1e-12)


def test_efficiency_and_dummy_on_a_nonlinear_model():
    """sum_i phi_i = f(x) - f(baseline); a feature the model ignores gets exactly 0."""
    rng = np.random.default_rng(1)
    bg, q = rng.normal(size=(40, 5)), rng.normal(size=(3, 5))
    f = lambda Z: np.tanh(Z[:, 0] * Z[:, 1]) + Z[:, 2] ** 2       # feature 3 and 4 unused
    phi = exact_shapley_values(f, bg, q)
    base = bg.mean(axis=0)
    assert np.allclose(phi.sum(axis=1), f(q) - f(base[None].repeat(len(q), 0)), atol=1e-12)
    assert np.all(phi[:, 3:] == 0.0)


def test_symmetry():
    """Two features that enter the model symmetrically, with equal values, get equal phi."""
    bg = np.zeros((10, 3))
    q = np.array([[1.0, 1.0, 2.0]])
    phi = exact_shapley_values(lambda Z: Z[:, 0] * Z[:, 1] + Z[:, 2], bg, q)
    assert phi[0, 0] == pytest.approx(phi[0, 1], abs=1e-15)


def test_one_model_call_scores_every_coalition_of_every_query():
    calls = []
    def f(Z):
        calls.append(Z.shape)
        return Z.sum(axis=1)
    exact_shapley_values(f, np.zeros((5, 4)), np.ones((3, 4)))
    assert calls == [(3 * 2 ** 4, 4)]
    assert coalition_masks(4).shape == (16, 4)


def test_equals_the_official_imputation_game_computed_exactly():
    """Same numbers as shapiq's ExactComputer on the game of the official
    get_tabpfn_imputation_explainer (a RandomForest stands in for TabPFN)."""
    pytest.importorskip("tabpfn_extensions")
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from shapiq import ExactComputer
    from tabpfn_extensions.interpretability import shapiq as tx
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4, n_redundant=0,
                               random_state=3)
    bg, q = X[:250], X[250:254]
    rf = RandomForestClassifier(n_estimators=30, random_state=0).fit(bg, y[:250])
    ours = exact_shapley_values(lambda Z: rf.predict_proba(Z)[:, 1], bg, q)
    ref = []
    for x in q:
        ex = tx.get_tabpfn_imputation_explainer(model=rf, data=bg, index="SV", max_order=1,
                                                class_index=1, random_state=0)
        ex.imputer.fit(x)
        ref.append(np.asarray(ExactComputer(ex.imputer, n_players=6)("SV", 1).get_n_order_values(1)).ravel())
    assert np.abs(ours - np.array(ref)).max() < 1e-12
