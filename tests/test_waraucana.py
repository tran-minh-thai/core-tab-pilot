"""W-Araucana as described: equal to the original code where the description and the code agree,
and each of the four described differences checked against its definition."""
from __future__ import annotations
import math

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from src.neighbourhood import mixed, nearest
from src.waraucana import (OneHot, WAraucana, local_importances, minority_target, normalise_weights,
                           surrogate_neighbourhood)
from src.waraucana_orig import AraucanaExplainer, compute_local_weights


def _numeric(seed=0, n=300, d=5):
    X, y = make_classification(n_samples=n, n_features=d, n_informative=3, n_redundant=0, random_state=seed)
    model = LogisticRegression(max_iter=1000).fit(X, y)
    return X, y, model


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("rank", [0, 1, 2])
def test_equals_the_original_code_where_they_agree(weighted, rank):
    X, y, model = _numeric()
    q = np.argsort(np.abs(model.predict_proba(X)[:, 1] - 0.5), kind="stable")[rank]   # near the boundary:
    x = X[q] + 0.01                                                                  # both labels nearby
    new = WAraucana(X, y, model, [], feature_names=[f"f{j}" for j in range(5)], use_weighting=weighted,
                    random_state=3, broad_k=120, perm_repeats=4, scoring="accuracy")
    old = AraucanaExplainer(X, model, [f"f{j}" for j in range(5)], use_weighting=weighted, random_state=3)
    if weighted:
        old.set_weights(compute_local_weights(model, X, model.predict(X), x, k=120, perm_repeats=4, random_state=3))
    r_new, r_old = new.explain(x), old.explain(x)
    assert r_old is not None and r_new["explained"] and not r_new["expanded"]
    assert not weighted or np.array_equal(r_new["weights"], old.weights)
    assert sorted(r_new["index"]) == sorted(np.argsort(old._distances(x))[:old.n_neighbors])
    assert r_new["rule"] == r_old["rule"] and r_new["fidelity_fit"] == r_old["fidelity"]
    assert (r_new["tree_depth"], r_new["n_internal_nodes"]) == (r_old["tree_depth"], r_old["n_internal_nodes"])
    assert set(r_new["top_features"]) == set(r_old["top_features"])


def test_categorical_columns_use_the_mismatch_distance_and_one_hot_tree():
    rng = np.random.default_rng(1)
    n = 240
    cat = rng.integers(0, 4, n).astype(float)
    num = rng.normal(size=(n, 2))
    y = ((cat == 2) ^ (num[:, 0] > 0.8)).astype(int)
    X = np.column_stack([num[:, 0], cat, num[:, 1]])
    model = LogisticRegression(max_iter=1000).fit(np.column_stack([X, cat == 2]), y)
    class Wrapped:                                     # a black box that reads the category properly
        def predict(self, Z):
            Z = np.atleast_2d(Z); return model.predict(np.column_stack([Z, Z[:, 1] == 2]))
    wa = WAraucana(X, y, Wrapped(), [1], feature_names=["a", "c", "b"], use_weighting=False)
    two = [i for i in range(n) if len(set(wa.labels[nearest(mixed(X, X[i], [1]), wa.n)])) == 2]
    x = X[two[0]]                                       # a query whose N nearest rows carry both labels
    r = wa.explain(x)
    assert r["explained"] and not r["expanded"]
    assert list(r["index"]) == list(nearest(mixed(X, x, [1]), wa.n))
    assert list(r["index"]) != list(nearest(np.linalg.norm(X - x, axis=1), wa.n))  # codes would differ
    tree_imp = r["surrogate"].feature_importances_
    per_column = [tree_imp[[k for k, j in enumerate(wa.encoder.source) if j == c]].sum() for c in range(3)]
    assert all(t < 3 for t in r["top_features"]) and np.isclose(sum(per_column), 1.0)
    assert r["top_features"][0] == int(np.argmax(per_column))
    assert all(name.split(" ")[0] in ("a", "b", "c") for name in wa.encoder.names)
    assert sum(name.startswith("c = ") for name in wa.encoder.names) == 4
    assert np.array_equal(wa.surrogate_predict(r, X[r["index"]]),
                          r["surrogate"].predict(wa.encoder.transform(X[r["index"]])))


def test_one_hot_levels_and_unseen_level():
    X = np.array([[0.5, 1.0], [1.5, 3.0], [2.5, 1.0]])
    enc = OneHot(X, [1], ["num", "cat"])
    assert enc.names == ["num", "cat = 1", "cat = 3"] and enc.source == [0, 1, 1]
    assert np.array_equal(enc.transform([[9.0, 3.0], [9.0, 7.0]]), [[9.0, 0.0, 1.0], [9.0, 0.0, 0.0]])


def test_expansion_reaches_m_rows_of_the_missing_label():
    dist = np.arange(12, dtype=float)
    labels = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1])
    h = surrogate_neighbourhood(dist, labels, n=3, m=2)
    assert h["expanded"] and not h["exhausted"] and list(h["index"]) == list(range(7))   # rows 4 and 6
    h = surrogate_neighbourhood(dist, labels, n=3, m=9)
    assert h["exhausted"] and list(h["index"]) == list(range(12))                        # up to the last 1
    h = surrogate_neighbourhood(dist, labels, n=5, m=2)
    assert not h["expanded"] and list(h["index"]) == list(range(5))                      # both labels present
    h = surrogate_neighbourhood(dist, np.zeros(12, dtype=int), n=3, m=2)
    assert h["index"] is None and "one label" in h["reason"]


def test_minority_target_and_weight_fallback():
    assert minority_target(20, [0] * 80 + [1] * 20) == math.ceil(20 * 0.2)
    assert minority_target(20, [0] * 99 + [1]) == 2                                      # at least two
    w, fb = normalise_weights([0.2, -0.1, 0.4])
    assert not fb and np.allclose(w, np.array([0.2, 0.0, 0.4]) / (0.6 / 3))
    w, fb = normalise_weights([-0.1, 0.0])
    assert fb and np.array_equal(w, [1.0, 1.0])


def test_importances_are_f1_on_the_unweighted_mixed_neighbourhood():
    from sklearn.inspection import permutation_importance
    X, y, model = _numeric(seed=2)
    X = np.column_stack([X, 10.0 * np.random.default_rng(0).integers(0, 3, len(X))])   # codes far apart
    m2 = LogisticRegression(max_iter=1000).fit(X, y)
    x = X[10]
    got = local_importances(m2, X, m2.predict(X), x, [5], k=80, perm_repeats=3, random_state=0)
    broad = np.argpartition(mixed(X, x, [5]), 79)[:80]
    ref = permutation_importance(m2, X[broad], m2.predict(X)[broad], n_repeats=3, random_state=0, scoring="f1")
    assert np.array_equal(got, ref.importances_mean)
    by_codes = np.argpartition(np.linalg.norm(X - x, axis=1), 79)[:80]
    assert set(broad) != set(by_codes)                              # the data can tell the two apart


def test_v2_defaults_to_f1_on_model_labels():
    X, y, model = _numeric(seed=5)
    flip = np.random.default_rng(0).random(len(y)) < 0.2
    y_noisy = np.where(flip, 1 - y, y)                          # true labels differ from the model's
    wa = WAraucana(X, y_noisy, model, [], use_weighting=True, broad_k=100, perm_repeats=3, random_state=1)
    q = int(np.argsort(np.abs(model.predict_proba(X)[:, 1] - 0.5))[0])
    r = wa.explain(X[q])
    expected = normalise_weights(local_importances(model, X, model.predict(X), X[q], [], 100, 3, 1, "f1"))[0]
    assert np.array_equal(r["weights"], expected)
    on_truth = normalise_weights(local_importances(model, X, y_noisy, X[q], [], 100, 3, 1, "f1"))[0]
    on_acc = normalise_weights(local_importances(model, X, model.predict(X), X[q], [], 100, 3, 1, "accuracy"))[0]
    assert not np.array_equal(expected, on_truth) and not np.array_equal(expected, on_acc)


def test_importance_of_a_categorical_column_is_summed_over_its_indicators():
    rng = np.random.default_rng(3)
    n = 300
    cat = rng.integers(0, 4, n).astype(float)
    X = np.column_stack([rng.normal(size=n), cat, rng.normal(size=n)])
    y = (cat >= 2).astype(int)                                   # only the category decides
    class ByCategory:
        def predict(self, Z):
            return (np.atleast_2d(Z)[:, 1] >= 2).astype(int)
    wa = WAraucana(X, y, ByCategory(), [1], use_weighting=False, neighborhood_frac=0.3)
    two = [i for i in range(n) if len(set(wa.labels[nearest(mixed(X, X[i], [1]), wa.n)])) == 2]
    r = wa.explain(X[two[0]])
    assert r["explained"] and r["top_features"] == [1]
    assert all(name.startswith("x1 = ") for name in (c.split(" <= ")[0].split(" > ")[0] for c in r["rule"]))
