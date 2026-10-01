"""
Distances that pick the neighbourhood of a local surrogate, for tables with categorical columns.

  euclidean  the distance of the original W-Araucana code: Euclidean over every column, so the
             (standardised) codes of a categorical column enter as numbers
  mixed      the distance as the W-Araucana manuscript defines it: per column, the difference
             of the standardised values for a numerical column and the mismatch indicator for a
             categorical one, combined as a (weighted) Euclidean norm
  gower      the Gower distance of the original Araucana method: 1 - mean per-column
             similarity, with similarity 1 - |difference| / range for a numerical column and
             the match indicator for a categorical one

All take a feature matrix X (n, d), one row x, the categorical column indices, and optional
per-column weights w (applied to squared terms for euclidean and mixed, to similarities for
gower); weights are used as given.
"""
from __future__ import annotations
import numpy as np


def _cat_mask(d: int, categorical) -> np.ndarray:
    m = np.zeros(d, dtype=bool)
    m[list(categorical or [])] = True
    return m


def euclidean(X, x, categorical=None, w=None) -> np.ndarray:
    diff = np.asarray(X, dtype=float) - np.asarray(x, dtype=float)
    w = np.ones(diff.shape[1]) if w is None else np.asarray(w, dtype=float)
    return np.sqrt((w * diff ** 2).sum(axis=1))


def mixed(X, x, categorical=None, w=None) -> np.ndarray:
    X = np.asarray(X, dtype=float); x = np.asarray(x, dtype=float)
    cat = _cat_mask(X.shape[1], categorical)
    s = X - x
    s[:, cat] = (X[:, cat] != x[cat]).astype(float)
    w = np.ones(X.shape[1]) if w is None else np.asarray(w, dtype=float)
    return np.sqrt((w * s ** 2).sum(axis=1))


def gower(X, x, categorical=None, w=None, ranges=None) -> np.ndarray:
    """ranges: per-column ranges of the reference data (default: of X itself); a column with
    zero range contributes similarity 1."""
    X = np.asarray(X, dtype=float); x = np.asarray(x, dtype=float)
    cat = _cat_mask(X.shape[1], categorical)
    r = (X.max(axis=0) - X.min(axis=0)) if ranges is None else np.asarray(ranges, dtype=float)
    r = np.where(r > 0, r, 1.0)
    sim = 1.0 - np.minimum(np.abs(X - x) / r, 1.0)
    sim[:, cat] = (X[:, cat] == x[cat]).astype(float)
    w = np.ones(X.shape[1]) if w is None else np.asarray(w, dtype=float)
    return 1.0 - (w * sim).sum(axis=1) / w.sum()


def nearest(dist: np.ndarray, n: int) -> np.ndarray:
    """Indices of the n smallest distances, ties broken by row order (as a stable argsort)."""
    return np.argsort(dist, kind="stable")[:n]


DISTANCES = {"euclidean": euclidean, "mixed": mixed, "gower": gower}
