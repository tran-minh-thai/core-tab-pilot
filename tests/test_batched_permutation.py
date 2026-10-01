"""Batched permutation importance must equal sklearn's exactly, not approximately."""
from __future__ import annotations
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier

from src.batched_permutation import compute_local_weights_batched, permutation_importance_batched
from src.waraucana_orig import compute_local_weights


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=200, n_features=6, n_informative=3, n_redundant=1,
                               random_state=4)
    return X, y


MODELS = {
    "forest": lambda: RandomForestClassifier(n_estimators=20, random_state=0),
    "logistic": lambda: LogisticRegression(max_iter=500),
    "knn": lambda: KNeighborsClassifier(7),
}


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("n_repeats, random_state", [(1, 0), (3, 42), (5, 11), (5, 12345)])
def test_equals_sklearn_exactly(data, model, n_repeats, random_state):
    X, y = data
    est = MODELS[model]().fit(X, y)
    ref = permutation_importance(est, X[:120], y[:120], n_repeats=n_repeats, random_state=random_state)
    got = permutation_importance_batched(est, X[:120], y[:120], n_repeats=n_repeats,
                                         random_state=random_state)
    assert np.array_equal(got.importances, ref.importances)
    assert np.array_equal(got.importances_mean, ref.importances_mean)
    assert np.array_equal(got.importances_std, ref.importances_std)
    assert np.any(ref.importances != 0), "a comparison of all-zero importances would prove nothing"


def test_labels_other_than_model_predictions(data):
    """W-Araucana can score against true labels (ablation) or model predictions."""
    X, y = data
    est = RandomForestClassifier(n_estimators=20, random_state=1).fit(X[:100], y[:100])
    ref = permutation_importance(est, X[100:], y[100:], n_repeats=4, random_state=7)
    got = permutation_importance_batched(est, X[100:], y[100:], n_repeats=4, random_state=7)
    assert np.array_equal(got.importances, ref.importances)


def test_one_predict_call(data):
    X, y = data

    class Counting(LogisticRegression):
        calls = []

        def predict(self, X):
            Counting.calls.append(len(X))
            return super().predict(X)

    est = Counting(max_iter=500).fit(X, y)
    Counting.calls.clear()
    permutation_importance_batched(est, X[:50], y[:50], n_repeats=3, random_state=0)
    assert Counting.calls == [50 * (1 + 6 * 3)]


@pytest.mark.parametrize("k", [50, 150, 200])
def test_local_weights_equal_the_original(data, k):
    X, y = data
    est = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    for i in (0, 17, 99):
        ref = compute_local_weights(est, X, est.predict(X), X[i], k=k, perm_repeats=3, random_state=11)
        got = compute_local_weights_batched(est, X, est.predict(X), X[i], k=k, perm_repeats=3,
                                            random_state=11)
        assert np.array_equal(got, ref)


@pytest.mark.parametrize("model", sorted(MODELS))
@pytest.mark.parametrize("n_repeats, random_state", [(1, 0), (5, 11)])
def test_f1_equals_sklearn_f1_scorer_exactly(data, model, n_repeats, random_state):
    X, y = data
    est = MODELS[model]().fit(X, y)
    ref = permutation_importance(est, X[:120], y[:120], n_repeats=n_repeats, random_state=random_state,
                                 scoring="f1")
    got = permutation_importance_batched(est, X[:120], y[:120], n_repeats=n_repeats,
                                         random_state=random_state, scoring="f1")
    assert np.array_equal(got.importances, ref.importances)
    assert np.any(ref.importances != 0)
    acc = permutation_importance_batched(est, X[:120], y[:120], n_repeats=n_repeats, random_state=random_state)
    assert not np.array_equal(acc.importances, got.importances)              # the two scorings differ here


def test_f1_without_any_positive_is_zero_everywhere(data):
    X, y = data
    est = LogisticRegression(max_iter=500).fit(X, y)
    neg = X[est.predict(X) == 0][:40]
    got = permutation_importance_batched(est, neg, np.zeros(len(neg), dtype=int), n_repeats=3,
                                         random_state=0, scoring="f1")
    ref = permutation_importance(est, neg, np.zeros(len(neg), dtype=int), n_repeats=3, random_state=0,
                                 scoring="f1")
    assert np.array_equal(got.importances, ref.importances)
