"""The official tabpfn-extensions adapters are called as intended.

The recontextualize tests run the real shapiq TabPFNExplainer. Its value function only needs
an estimator with fit / predict_proba, so a k-NN classifier stands in for TabPFN; k-NN stores
its training rows, which lets the test see which context the estimator ends up fitted on.
"""
from __future__ import annotations
import numpy as np
import pytest

pytest.importorskip("tabpfn_extensions")

from sklearn.datasets import make_classification
from sklearn.neighbors import KNeighborsClassifier

from src.explainers import ShapiqTabPFNExplainer


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=100, n_features=4, n_informative=3, n_redundant=0,
                               random_state=0)
    return X, y


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="unknown SHAP removal method"):
        ShapiqTabPFNExplainer(method="kernel")


@pytest.mark.parametrize("method, adapter", [
    ("impute", "get_tabpfn_imputation_explainer"),
    ("recontextualize", "get_tabpfn_explainer"),
    ("inf", "get_tabpfn_inf_explainer"),
])
def test_each_method_calls_its_official_adapter(monkeypatch, data, method, adapter):
    from tabpfn_extensions.interpretability import shapiq as tx
    X, y = data
    calls = {}

    def fake(**kwargs):
        calls["adapter"] = adapter
        calls["kwargs"] = kwargs
        raise RuntimeError("stop after the call")

    for name in ("get_tabpfn_imputation_explainer", "get_tabpfn_explainer",
                 "get_tabpfn_inf_explainer"):
        monkeypatch.setattr(tx, name, fake if name == adapter else None)
    with pytest.raises(RuntimeError, match="stop after the call"):
        ShapiqTabPFNExplainer(method=method, random_state=3).attribute(object(), X, y, X[0])
    kw = calls["kwargs"]
    assert calls["adapter"] == adapter
    assert kw["index"] == "SV" and kw["max_order"] == 1 and kw["random_state"] == 3
    # approximator and imputer are left to the adapter defaults
    assert "approximator" not in kw and "imputer" not in kw
    if method == "recontextualize":
        assert kw["x_test"] is kw["data"]
    else:
        assert "x_test" not in kw


def test_recontextualize_keeps_the_whole_context(data):
    X, y = data
    est = KNeighborsClassifier(5).fit(X, y)
    expl = ShapiqTabPFNExplainer(method="recontextualize", max_budget=16, random_state=0)
    phi = expl.attribute(est, X, y, X[0])
    assert phi.shape == (X.shape[1],) and np.all(np.isfinite(phi))
    assert est._fit_X.shape[0] == len(X), "the explainer left the estimator on a smaller context"
    assert expl.describe()["shap_approximator"] == "OddSHAP"


def test_adapter_default_would_shrink_the_context(data):
    """Documents the behaviour the wrapper guards against: without x_test, shapiq keeps 80%
    of C and re-fits the caller's estimator on it."""
    X, y = data
    est = KNeighborsClassifier(5).fit(X, y)
    ShapiqTabPFNExplainer(method="recontextualize", max_budget=16, random_state=0,
                          x_test=None).attribute(est, X, y, X[0])
    assert est._fit_X.shape[0] == int(0.8 * len(X))


@pytest.mark.parametrize("method, passed", [("impute", True), ("recontextualize", False),
                                            ("inf", False)])
def test_categorical_features_reach_only_the_imputation_adapter(monkeypatch, data, method, passed):
    from tabpfn_extensions.interpretability import shapiq as tx
    X, y = data
    seen = {}

    def fake(**kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after the call")

    for name in ("get_tabpfn_imputation_explainer", "get_tabpfn_explainer", "get_tabpfn_inf_explainer"):
        monkeypatch.setattr(tx, name, fake)
    with pytest.raises(RuntimeError, match="stop after the call"):
        ShapiqTabPFNExplainer(method=method, categorical_features=[1, 3]).attribute(object(), X, y, X[0])
    assert ("categorical_features" in seen) == passed
    if passed:
        assert seen["categorical_features"] == [1, 3]
