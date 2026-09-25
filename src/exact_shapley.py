"""
Exact Shapley values for many queries at once, from ONE call to the model.

The game is the one of the official imputation adapter
(tabpfn_extensions get_tabpfn_imputation_explainer, imputer "baseline"): for a query x and a
coalition S, v(S) = f(z) with z_j = x_j for j in S and z_j = mean of the background data
otherwise. Enumerating all 2^d coalitions for every query gives an (n_queries * 2^d, d)
matrix, which the model scores in a single batched call (for TabPFN: one pass against the
KV-cached context). The Shapley value of feature i is then

    phi_i = sum over S subset of N minus {i} of |S|! (d - |S| - 1)! / d! * (v(S + i) - v(S)),

which has no approximation error. Feasible while n_queries * 2^d rows fit in one batch,
in practice d up to about 12.

This equals shapiq's ExactComputer on the official imputation game (tests/test_exact_shapley.py)
and needs no explainer-noise control, because nothing is sampled.
"""
from __future__ import annotations
import itertools
import math

import numpy as np


def coalition_masks(d: int) -> np.ndarray:
    """All 2^d coalitions as a boolean (2^d, d) matrix; row index k has feature j present
    iff bit (d - 1 - j) of k is set."""
    return np.array(list(itertools.product([False, True], repeat=d)), dtype=bool)


def shapley_weights(d: int) -> np.ndarray:
    """w[s] = s! (d - s - 1)! / d! for coalition size s = 0..d-1."""
    return np.array([math.factorial(s) * math.factorial(d - s - 1) / math.factorial(d)
                     for s in range(d)])


def coalition_rows(background: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """The (n_queries * 2^d, d) matrix to score: every query under every coalition, absent
    features set to the background mean."""
    background = np.asarray(background, dtype=float)
    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    d = background.shape[1]
    base = background.mean(axis=0)
    masks = coalition_masks(d)
    return np.where(masks[None], queries[:, None, :], base[None, None, :]).reshape(-1, d)


def shapley_from_game_values(values: np.ndarray, d: int) -> np.ndarray:
    """values: (n_queries, 2^d) game values in coalition_masks order -> (n_queries, d)."""
    values = np.atleast_2d(values)
    masks = coalition_masks(d)
    sizes = masks.sum(axis=1)
    w = shapley_weights(d)
    phi = np.zeros((values.shape[0], d))
    for i in range(d):
        without_i = np.where(~masks[:, i])[0]
        with_i = without_i + (1 << (d - 1 - i))
        phi[:, i] = (values[:, with_i] - values[:, without_i]) @ w[sizes[without_i]]
    return phi


def exact_shapley_values(predict_pos, background, queries) -> np.ndarray:
    """Exact Shapley values of predict_pos (rows -> positive-class probability) for every
    query, from one call to predict_pos."""
    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    d = np.asarray(background).shape[1]
    values = np.asarray(predict_pos(coalition_rows(background, queries)), dtype=float)
    return shapley_from_game_values(values.reshape(len(queries), 2 ** d), d)
