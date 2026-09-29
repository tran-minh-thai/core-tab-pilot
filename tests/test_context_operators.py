"""Context operators of RQ1: sizes, shares, no repeated rows, refusal of infeasible levels."""
from __future__ import annotations
import numpy as np
import pytest

from src.context import class_ratio_context, resample_context


def _pool(n=400, n_pos=100, seed=0):
    rng = np.random.default_rng(seed)
    y = np.array([1] * n_pos + [0] * (n - n_pos)); rng.shuffle(y)
    return rng.normal(size=(n, 3)), y


@pytest.mark.parametrize("scale, expected_minority", [(1.0, 50), (0.5, 25), (0.25, 12)])
def test_class_ratio_sizes_and_shares(scale, expected_minority):
    X, y = _pool()                                     # minority share 0.25, |C| = 200
    for seed in range(5):
        Xc, yc, idx = class_ratio_context(X, y, 0.5, scale, np.random.default_rng(seed), return_index=True)
        assert len(idx) == 200 and len(np.unique(idx)) == 200          # no repeated row
        assert int((yc == 1).sum()) == expected_minority
        assert np.array_equal(X[idx], Xc) and np.array_equal(y[idx], yc)


def test_scale_one_matches_the_stratified_draw_counts():
    X, y = _pool(n=523, n_pos=124)
    _, yc = class_ratio_context(X, y, 0.5, 1.0, np.random.default_rng(1))
    _, ys = resample_context(X, y, 0.5, np.random.default_rng(1), stratified=True, bootstrap=False)
    assert abs(int(yc.sum()) - int(ys.sum())) <= 1 and abs(len(yc) - len(ys)) <= 1


def test_minority_is_the_rarer_label_even_when_it_is_zero():
    X, y = _pool(n=300, n_pos=220)                     # label 0 is the minority here
    _, yc = class_ratio_context(X, y, 0.5, 0.5, np.random.default_rng(2))
    assert int((yc == 0).sum()) == round(0.5 * 80 / 300 * 150)


def test_infeasible_level_is_refused():
    X, y = _pool(n=100, n_pos=10)
    with pytest.raises(ValueError, match="cannot draw"):
        class_ratio_context(X, y, 1.0, 0.5, np.random.default_rng(0))    # 5 minority, 95 majority of 90
    with pytest.raises(ValueError, match="two classes"):
        class_ratio_context(X, np.zeros(100), 0.5, 1.0, np.random.default_rng(0))
