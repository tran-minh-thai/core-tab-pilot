"""Neighbourhood distances against their definitions, and the original code's distance."""
from __future__ import annotations
import numpy as np
import pytest

from scripts.neighbourhood_overlap import jaccard, level_profile
from src.neighbourhood import euclidean, gower, mixed, nearest
from src.waraucana_orig import AraucanaExplainer


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=40), rng.integers(0, 4, 40).astype(float), rng.normal(size=40)])
    return X, X[3]


@pytest.mark.parametrize("weighted", [False, True])
def test_euclidean_is_the_original_codes_distance(weighted):
    X, x = _data()
    expl = AraucanaExplainer(X, None, ["a", "b", "c"], use_weighting=weighted)
    w = None
    if weighted:
        expl.set_weights([0.5, 2.0, 1.0]); w = expl.weights
    assert np.allclose(expl._distances(x), euclidean(X, x, w=w), atol=1e-12)


def test_mixed_counts_a_category_mismatch_as_one():
    X = np.array([[0.0, 0.0], [0.0, 1.0], [0.0, 3.0], [2.0, 0.0]])
    x = X[0]
    assert np.allclose(mixed(X, x, [1]), [0.0, 1.0, 1.0, 2.0])               # code 1 and code 3: both 1
    assert np.allclose(euclidean(X, x), [0.0, 1.0, 3.0, 2.0])                # the code distance
    assert np.allclose(mixed(X, x, [1], w=[4.0, 9.0]), [0.0, 3.0, 3.0, 4.0])
    Xn, xn = _data()
    assert np.allclose(mixed(Xn, xn, []), euclidean(Xn, xn))                  # no categorical column


def test_gower_by_hand():
    X = np.array([[0.0, 1.0], [2.0, 1.0], [1.0, 2.0], [4.0, 3.0]])           # ranges: 4 (numeric), cat
    x = X[0]
    # similarities: numeric 1 - |dx|/4, categorical match; distance = 1 - mean
    expected = [1 - (1 + 1) / 2, 1 - (0.5 + 1) / 2, 1 - (0.75 + 0) / 2, 1 - (0 + 0) / 2]
    assert np.allclose(gower(X, x, [1]), expected)
    assert np.allclose(gower(X, x, [1], w=[3.0, 1.0]), [1 - (3 * s + c) / 4 for s, c in
                                                          ((1, 1), (0.5, 1), (0.75, 0), (0, 0))])
    assert np.allclose(gower(X, x, [1], ranges=[8.0, 1.0])[1], 1 - (0.75 + 1) / 2)


def test_nearest_breaks_ties_by_row_order_and_jaccard():
    assert list(nearest(np.array([2.0, 1.0, 1.0, 0.0]), 3)) == [3, 1, 2]
    assert jaccard([1, 2, 3], [2, 3, 4]) == 0.5 and jaccard([], []) == 1.0


def test_level_profile_and_the_binary_mismatch_inflation():
    X = np.column_stack([np.r_[np.zeros(9), 1.0], np.arange(10) % 3, np.zeros(10)])
    p = level_profile(X, [0, 1])
    assert p["levels"] == {0: 2, 1: 3} and p["binary"] == 1 and p["three_or_more"] == 1
    assert p["max_binary_mismatch_sq"] == pytest.approx(1 / (0.9 * 0.1))
