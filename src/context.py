"""
Context-set transformation operators.
Phase 0 uses: stratified subsampling to a target |C|, plus bootstrap resampling of the
membership, so that two draws at the same |C| differ in which rows they contain.
"""
from __future__ import annotations
import numpy as np


def resample_context(X_pool, y_pool, frac: float, rng: np.random.Generator,
                     stratified: bool = True, bootstrap: bool = True, return_index: bool = False):
    """
    Draw one context set C from the training pool.
    frac: size of |C| relative to the pool. bootstrap=True draws with replacement, which
    changes the membership; stratified=True preserves the class proportions.
    return_index=True also returns the pool row indices (repeated rows appear repeatedly);
    it does not change the random stream, so the drawn C is the same either way.
    """
    X_pool = np.asarray(X_pool); y_pool = np.asarray(y_pool)
    n = len(y_pool)
    n_c = max(2, int(round(frac * n)))

    if not stratified:
        idx = rng.choice(n, size=n_c, replace=bootstrap)
        return (X_pool[idx], y_pool[idx], idx) if return_index else (X_pool[idx], y_pool[idx])

    classes, counts = np.unique(y_pool, return_counts=True)
    idx_all = []
    for cls, cnt in zip(classes, counts):
        cls_idx = np.where(y_pool == cls)[0]
        n_cls = max(1, int(round(frac * cnt)))
        take = rng.choice(cls_idx, size=n_cls, replace=bootstrap or n_cls > cnt)
        idx_all.append(take)
    idx = np.concatenate(idx_all)
    rng.shuffle(idx)
    return (X_pool[idx], y_pool[idx], idx) if return_index else (X_pool[idx], y_pool[idx])


def make_resamples(X_pool, y_pool, frac: float, M: int, seed: int,
                   stratified: bool = True):
    """Draw M independent context sets at one |C| level."""
    rng = np.random.default_rng(seed)
    return [resample_context(X_pool, y_pool, frac, rng, stratified=stratified)
            for _ in range(M)]


def class_ratio_context(X_pool, y_pool, frac: float, minority_scale: float,
                        rng: np.random.Generator, return_index: bool = False):
    """Draw a context of size round(frac * pool) WITHOUT replacement whose minority-class share is
    minority_scale times the share in the pool (binary labels).

    The minority class is the less frequent label of the pool (ties go to the smaller label).
    It gets round(minority_scale * p_min * |C|) rows, at least one, and the majority class the
    rest; a level that the pool cannot supply without replacement raises ValueError.
    """
    X_pool = np.asarray(X_pool); y_pool = np.asarray(y_pool)
    classes, counts = np.unique(y_pool, return_counts=True)
    if len(classes) != 2:
        raise ValueError(f"class_ratio_context needs two classes, got {classes.tolist()}")
    minority, majority = (0, 1) if counts[0] <= counts[1] else (1, 0)
    n = len(y_pool)
    n_c = int(round(frac * n))
    n_min = max(1, int(round(minority_scale * counts[minority] / n * n_c)))
    n_maj = n_c - n_min
    if n_min > counts[minority] or n_maj > counts[majority] or n_maj < 1:
        raise ValueError(f"cannot draw {n_min} minority and {n_maj} majority rows without "
                         f"replacement from a pool with {counts[minority]} and {counts[majority]}")
    take_min = rng.choice(np.where(y_pool == classes[minority])[0], size=n_min, replace=False)
    take_maj = rng.choice(np.where(y_pool == classes[majority])[0], size=n_maj, replace=False)
    idx = np.concatenate([take_min, take_maj])
    rng.shuffle(idx)
    return (X_pool[idx], y_pool[idx], idx) if return_index else (X_pool[idx], y_pool[idx])
