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


def _mixed_data(seed=5):
    """Two numerical and two categorical columns (integer codes); the mean of a code column
    is not one of its codes, so a mean baseline and a mode baseline differ."""
    rng = np.random.default_rng(seed)
    n = 300
    X = np.column_stack([rng.normal(size=n), rng.integers(0, 4, size=n).astype(float),
                         rng.normal(size=n), rng.choice([0.0, 1.0, 2.0], size=n, p=[0.2, 0.5, 0.3])])
    y = ((X[:, 0] + (X[:, 1] == 2) - (X[:, 3] == 0) + 0.3 * rng.normal(size=n)) > 0.5).astype(int)
    return X, y, [1, 3]


def test_categorical_baseline_is_the_mode_with_shapiq_tie_rule():
    from src.exact_shapley import baseline_values
    bg = np.array([[0.0, 2.0], [1.0, 1.0], [5.0, 1.0], [2.0, 2.0]])     # column 1: tie 1 vs 2
    base = baseline_values(bg, categorical=[1])
    assert base[0] == pytest.approx(2.0) and base[1] == 1.0            # smallest of the tied values
    assert baseline_values(bg)[1] == pytest.approx(1.5)                # numerical: mean


@pytest.mark.parametrize("seed", [5, 6, 7])
def test_equals_the_official_game_with_categorical_features(seed):
    """With categorical_features passed to the official adapter, shapiq fills absent categorical
    features with the mode; our batched path must compute the same game. A smooth model is used:
    a random forest is piecewise constant, and on some data the mean and the mode of a code
    column fall in the same leaf, which makes the two baselines indistinguishable."""
    pytest.importorskip("tabpfn_extensions")
    from sklearn.linear_model import LogisticRegression
    from shapiq import ExactComputer
    from tabpfn_extensions.interpretability import shapiq as tx
    X, y, cat = _mixed_data(seed)
    bg, q = X[:250], X[250:255]
    rf = LogisticRegression(max_iter=1000).fit(bg, y[:250])
    ours = exact_shapley_values(lambda Z: rf.predict_proba(Z)[:, 1], bg, q, categorical=cat)
    mean_based = exact_shapley_values(lambda Z: rf.predict_proba(Z)[:, 1], bg, q)
    ref = []
    for x in q:
        ex = tx.get_tabpfn_imputation_explainer(model=rf, data=bg, index="SV", max_order=1,
                                                class_index=1, random_state=0,
                                                categorical_features=list(cat))
        ex.imputer.fit(x)
        ref.append(np.asarray(ExactComputer(ex.imputer, n_players=4)("SV", 1).get_n_order_values(1)).ravel())
    ref = np.array(ref)
    assert np.abs(ours - ref).max() < 1e-12
    assert np.abs(mean_based - ref).max() > 1e-3        # the check can tell the two baselines apart


def test_official_adapter_explains_logits_of_a_model_that_has_them():
    """shapiq prefers predict_logits to predict_proba. TabPFNClassifier has both, so the official
    adapter explains the logit of the positive class while our exact path explains its probability;
    a stand-in without predict_logits (the tests above) cannot show this."""
    pytest.importorskip("tabpfn_extensions")
    from sklearn.linear_model import LogisticRegression
    from shapiq import ExactComputer
    from tabpfn_extensions.interpretability import shapiq as tx

    class WithLogits(LogisticRegression):
        def predict_logits(self, X):
            z = self.decision_function(X)
            return np.column_stack([-z / 2, z / 2])

    X, y, _ = _mixed_data()
    bg, q = X[:250], X[250:253]
    m = WithLogits(max_iter=1000).fit(bg, y[:250])
    logit = exact_shapley_values(lambda Z: m.predict_logits(Z)[:, 1], bg, q)
    prob = exact_shapley_values(lambda Z: m.predict_proba(Z)[:, 1], bg, q)
    ref = []
    for x in q:
        ex = tx.get_tabpfn_imputation_explainer(model=m, data=bg, index="SV", max_order=1, class_index=1,
                                                random_state=0)
        ex.imputer.fit(x)
        ref.append(np.asarray(ExactComputer(ex.imputer, n_players=4)("SV", 1).get_n_order_values(1)).ravel())
    assert np.abs(logit - np.array(ref)).max() < 1e-10
    assert np.abs(prob - np.array(ref)).max() > 1e-2
