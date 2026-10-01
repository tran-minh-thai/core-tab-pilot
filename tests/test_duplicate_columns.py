"""Duplicated columns and the split of rank disagreement by feature pair, checked against their
definitions written out independently."""
from __future__ import annotations
import itertools

import numpy as np
import pytest

from src import metrics as MT
from src.data import duplicate_column_pairs


def _by_definition(attrs):
    """Count, for every feature pair, the context pairs that order it in opposite strict directions."""
    a = np.abs(np.asarray(attrs, dtype=float))
    M, d = a.shape
    out = np.zeros((d, d), dtype=int)
    for i, j in itertools.combinations(range(d), 2):
        for m1, m2 in itertools.combinations(range(M), 2):
            if (a[m1, i] - a[m1, j]) * (a[m2, i] - a[m2, j]) < 0:
                out[i, j] += 1
    return out


@pytest.mark.parametrize("seed", range(5))
def test_discordance_matches_its_definition(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(7, 5))
    a[2, 1] = a[2, 3]                       # a tie in one context: not a disagreement
    a[:, 4] = -a[:, 0]                      # equal |phi| everywhere: never a disagreement
    got = MT.discordance_by_pair(a)
    assert np.array_equal(got, _by_definition(a))
    assert got[0, 4] == 0 and np.all(np.tril(got) == 0)


def test_discordance_total_is_the_summed_kendall_distance():
    a = np.array([[3., 2., 1.], [1., 2., 3.], [3., 1., 2.]])
    # orders 0>1>2, 2>1>0, 0>2>1: distances 3 (first, second), 1 (first, third), 2 (second, third)
    assert MT.discordance_by_pair(a).sum() == 6


def test_duplicates_are_found_and_lookalikes_are_not():
    rng = np.random.default_rng(0)
    n = 200
    base = rng.normal(size=n)
    cat = rng.integers(0, 3, size=n).astype(float)
    ids = rng.permutation(n).astype(float)
    cols = {
        "base": base,
        "rescaled": 250 * base + 3,                       # an affine copy
        "relabelled": np.array([2., 0., 1.])[cat.astype(int)],
        "cat": cat,                                        # a relabelled categorical copy
        "near": base + rng.normal(scale=1e-3, size=n),    # correlation ~1, every value distinct: not a copy
        "monotone": np.exp(base),                          # one-to-one but not affine: not reported
        "coarse": np.round(base),                          # a function of base, not one-to-one
        "id_a": ids, "id_b": (ids * 7) % n,                # categorical, all values distinct: vacuous
        "const_a": np.ones(n), "const_b": np.ones(n),      # constant: not a pair
    }
    names = list(cols)
    categorical = [names.index(c) for c in ("relabelled", "cat", "id_a", "id_b")]
    X = np.column_stack(list(cols.values()))
    checked, pairs = duplicate_column_pairs(X, categorical)
    assert checked == len(names) * (len(names) - 1) // 2
    assert {(names[i], names[j]) for i, j in pairs} == {("base", "rescaled"), ("relabelled", "cat")}


def test_a_numeric_and_a_categorical_copy_are_found():
    rng = np.random.default_rng(1)
    v = rng.choice([1., 2., 5., 9., 20.], size=100)          # numeric, repeated values, codes not affine in v
    codes = np.searchsorted(np.unique(v), v).astype(float)  # the same values as categorical codes
    assert duplicate_column_pairs(np.column_stack([v, codes]), categorical=[1])[1] == [(0, 1)]
    assert duplicate_column_pairs(np.column_stack([v, v ** 2]))[1] == []          # numeric, not affine


def test_different_missing_rows_are_not_a_copy():
    a = np.arange(10, dtype=float)
    b = a.copy()
    b[3] = np.nan                                          # b lacks a row that a has
    c = a.copy(); a2 = a.copy()
    c[5] = np.nan; a2[5] = np.nan                          # same missing row: still a copy
    assert duplicate_column_pairs(np.column_stack([a, b]))[1] == []
    assert duplicate_column_pairs(np.column_stack([b, a]))[1] == []                # either order
    assert duplicate_column_pairs(np.column_stack([a2, c]))[1] == [(0, 1)]


@pytest.mark.parametrize("seed", range(4))
def test_kendall_distance_matches_scipy_tau(seed):
    from scipy.stats import kendalltau
    a = np.random.default_rng(seed).normal(size=(6, 7))                  # no ties
    taus = [kendalltau(np.abs(a[i]), np.abs(a[j])).statistic for i, j in itertools.combinations(range(6), 2)]
    assert MT.kendall_distance(a) == pytest.approx((1 - np.mean(taus)) / 2, abs=1e-12)


def test_kendall_distance_extremes():
    a = np.tile(np.arange(1.0, 6.0), (4, 1))
    assert MT.kendall_distance(a) == 0.0
    assert MT.kendall_distance(np.vstack([a[0], a[0][::-1]])) == 1.0              # full reversal
    with np.errstate(all="raise"):                                              # no 0/0 on the way
        assert np.isnan(MT.kendall_distance(a[:1])) and np.isnan(MT.kendall_distance(a[:, :1]))
