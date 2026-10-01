"""
Permutation feature importance with ONE call to the model.

sklearn.inspection.permutation_importance scores the model once on X and once per
(feature, repeat) on a permuted copy, i.e. 1 + d * n_repeats separate predict calls. For
TabPFN every call re-enters the model, and this is the dominant cost of the W-Araucana
weights. Here every permuted copy is built first, exactly as sklearn builds it, and all of
them are scored in a single batched predict call.

The values are identical to sklearn's, not approximately equal, provided the model scores
each row independently of the other rows in the batch (true for sklearn estimators; checked
for TabPFN by scripts/timing_probe). Identity with sklearn 1.9.1 rests on reproducing its
procedure (sklearn/inspection/_permutation_importance.py):
  - one seed is drawn from random_state, and every column gets a fresh RandomState(seed);
  - per repeat, an index array is shuffled in place and the column is re-indexed by it, so
    the permutations compose across repeats;
  - the default score is estimator.score, i.e. accuracy of estimator.predict; scoring="f1" is
    sklearn's "f1" scorer, f1_score of estimator.predict for the positive label 1 (0 when no
    row is predicted or labelled positive);
  - max_samples = 1.0 (all rows) and no sample weights, as W-Araucana uses it.
tests/test_batched_permutation.py checks equality against sklearn itself.

compute_local_weights_batched is compute_local_weights of src/waraucana_orig.py with only
the permutation_importance call replaced; that module is left unchanged.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils import Bunch, check_random_state


def permuted_copies(X: np.ndarray, n_repeats: int, random_state) -> list[np.ndarray]:
    """The d * n_repeats permuted copies of X in sklearn's order (feature-major)."""
    rs = check_random_state(random_state)
    seed = rs.randint(np.iinfo(np.int32).max + 1)
    n, d = X.shape
    copies = []
    for col in range(d):
        rs_col = check_random_state(seed)
        Xp = X.copy()
        idx = np.arange(n)
        for _ in range(n_repeats):
            rs_col.shuffle(idx)
            Xp[:, col] = Xp[idx, col]
            copies.append(Xp.copy())
    return copies


SCORERS = {"accuracy": accuracy_score, "f1": lambda y, p: f1_score(y, p, zero_division=0.0)}


def permutation_importance_batched(estimator, X, y, *, n_repeats: int = 5, random_state=None,
                                   scoring: str = "accuracy") -> Bunch:
    """Same result as sklearn.inspection.permutation_importance(estimator, X, y,
    n_repeats=n_repeats, random_state=random_state, scoring=...) with scoring None (accuracy)
    or "f1", from one predict."""
    score = SCORERS[scoring]
    X = np.asarray(X)
    y = np.asarray(y)
    n, d = X.shape
    blocks = [X] + permuted_copies(X, n_repeats, random_state)
    pred = np.asarray(estimator.predict(np.concatenate(blocks, axis=0)))
    scores = np.array([score(y, pred[b * n:(b + 1) * n]) for b in range(len(blocks))])
    importances = scores[0] - scores[1:].reshape(d, n_repeats)
    return Bunch(importances_mean=np.mean(importances, axis=1),
                 importances_std=np.std(importances, axis=1),
                 importances=importances)


def compute_local_weights_batched(model, X_pool, y_pool, x, k=500, perm_repeats=5, random_state=42):
    """compute_local_weights (src/waraucana_orig.py) with the batched permutation step."""
    X_pool = np.asarray(X_pool); y_pool = np.asarray(y_pool)
    x = np.asarray(x, dtype=float).ravel()
    k = min(k, len(X_pool))
    dist = np.linalg.norm(X_pool - x, axis=1)
    broad_idx = np.argpartition(dist, k - 1)[:k]
    pi = permutation_importance_batched(model, X_pool[broad_idx], y_pool[broad_idx],
                                        n_repeats=perm_repeats, random_state=random_state)
    return pi.importances_mean
