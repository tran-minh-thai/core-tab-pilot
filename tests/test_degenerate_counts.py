"""Single-class neighbourhoods are excluded from the fidelity median but always counted."""
from __future__ import annotations
import numpy as np
import pytest
from sklearn.datasets import make_classification

from src import pilot_core as PC
from src.models import SklearnContextModel


class _ConstantClassifier:
    """Predicts one class everywhere, so every neighbourhood is single-class."""
    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.column_stack([np.ones(len(X)), np.zeros(len(X))])

    def score(self, X, y):
        return float(np.mean(self.predict(X) == y))


class _ThresholdClassifier(_ConstantClassifier):
    """Class 1 iff feature 0 > 0: neighbourhoods far from that line are single-class."""
    def predict(self, X):
        return (np.asarray(X)[:, 0] > 0).astype(int)

    def predict_proba(self, X):
        p = self.predict(X).astype(float)
        return np.column_stack([1 - p, p])


@pytest.fixture(scope="module")
def pool():
    X, y = make_classification(n_samples=400, n_features=5, random_state=1)
    return X, y


def _run(model, X, y, queries):
    feat = [f"f{i}" for i in range(X.shape[1])]
    return PC.waraucana_orig_dataset(model, X, y, queries, feat,
                                      use_weighting=False, use_smote=False, seed=0)


def test_all_degenerate_dataset_is_reported_not_dropped(pool):
    X, y = pool
    out = _run(SklearnContextModel(lambda: _ConstantClassifier()), X, y, X[:7])
    assert out is not None
    assert out["n_queries"] == 7 and out["n_degenerate"] == 7 and out["n_used"] == 0
    assert np.isnan(out["fidelity"])


def test_mixed_dataset_counts_match_a_direct_recount(pool):
    X, y = pool
    far = X[:3].copy(); far[:, 0] = X[:, 0].max() + 5.0      # deep inside class 1
    near = X[3:6].copy(); near[:, 0] = 0.0                    # on the decision line
    queries = np.vstack([far, near])
    out = _run(SklearnContextModel(lambda: _ThresholdClassifier()), X, y, queries)
    # recount from the definition: a query is degenerate iff its 20 nearest pool rows
    # (n_neighbors = max(20, 5% of 400)) all fall on one side of feature 0 = 0
    expected = 0
    for x in queries:
        idx = np.argsort(np.linalg.norm(X - x, axis=1))[:20]
        expected += len(np.unique(X[idx, 0] > 0)) == 1
    assert out["n_queries"] == len(queries)
    assert out["n_degenerate"] == expected
    assert 0 < expected < len(queries), "the case must contain both kinds of query"
    assert out["n_used"] + out["n_degenerate"] == out["n_queries"]
