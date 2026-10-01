"""
W-Araucana as its manuscript describes it, for tables with categorical columns. The code the
manuscript's numbers came from (src/waraucana_orig.py, kept unchanged as a reference) differs
from the description in three places; this module follows the description:

  distance       Eq. (2): per column, the standardised difference for a numerical column and the
                 mismatch indicator for a categorical one (src.neighbourhood.mixed), weighted by
                 the local importances for the surrogate neighbourhood; the broad neighbourhood of
                 Algorithm 1 uses the same distance with every weight 1 ("unweighted")
  importances    Algorithm 1 scores the permutations with F1 (the original code: accuracy)
  one class      Algorithm 2: when the N nearest rows carry one black-box label only, the next
                 nearest rows are appended until the missing label has m rows (the original
                 code drops the query). m follows the minority share of the context, as the
                 manuscript asks: m = max(2, ceil(N * minority share))

and one choice the manuscript leaves open: the surrogate tree sees the categorical columns
one-hot encoded (levels taken from the context), so a rule reads "column = level"; the black box
and the distance see the columns as they are.

With no categorical column, accuracy scoring and two labels among the N nearest rows, the
neighbourhood, the weights and the tree are those of the original code
(tests/test_waraucana.py). SMOTE (variants V3, V4) is not part of RQ2 and is not implemented.
"""
from __future__ import annotations
import math

import numpy as np
from sklearn.tree import DecisionTreeClassifier

from src.batched_permutation import permutation_importance_batched
from src.neighbourhood import mixed, nearest


def normalise_weights(importances) -> tuple[np.ndarray, bool]:
    """Clip to non-negative and divide by the mean (as the original code); all zero -> all one.
    Returns the weights and whether the all-one fallback was used."""
    w = np.clip(np.asarray(importances, dtype=float), 0, None)
    if w.sum() <= 0:
        return np.ones_like(w), True
    return w / w.mean(), False


def local_importances(model, X, labels, x, categorical, k: int, perm_repeats: int, random_state,
                      scoring: str = "f1") -> np.ndarray:
    """Algorithm 1: permutation importances on the k rows nearest to x (unweighted Eq. (2))."""
    X = np.asarray(X, dtype=float); labels = np.asarray(labels)
    k = min(k, len(X))
    # the k nearest rows in argpartition's order, as the original code takes them: the permuted
    # copies depend on the row order, so another order would give other (equally valid) values
    broad = np.argpartition(mixed(X, x, categorical), k - 1)[:k]
    return permutation_importance_batched(model, X[broad], labels[broad], n_repeats=perm_repeats,
                                          random_state=random_state, scoring=scoring).importances_mean


def minority_target(n_neighbours: int, y_context) -> int:
    """m of Algorithm 2, tuned to the minority share of the context labels."""
    y = np.asarray(y_context)
    share = np.bincount(y.astype(int), minlength=2).min() / len(y)
    return max(2, math.ceil(n_neighbours * share))


def surrogate_neighbourhood(dist: np.ndarray, labels: np.ndarray, n: int, m: int) -> dict:
    """The n nearest rows; if they carry one label only, the next nearest rows are appended until
    the missing label has m rows, or until the rows run out (exhausted)."""
    order = nearest(dist, len(dist))
    idx = order[:n]
    present = np.unique(labels[idx])
    out = {"expanded": False, "exhausted": False}
    if len(present) == 2:
        return {**out, "index": idx}
    missing = 1 - int(present[0])
    hits = np.flatnonzero(labels[order] == missing)
    if len(hits) == 0:
        return {**out, "index": None, "reason": "the black box gives one label to the whole context"}
    take = hits[m - 1] + 1 if len(hits) >= m else hits[-1] + 1
    return {"index": order[:max(n, take)], "expanded": True, "exhausted": bool(len(hits) < m)}


class OneHot:
    """Numerical columns as they are; each categorical column replaced by one indicator per level
    seen in the reference data (a level never seen gives all zeros)."""

    def __init__(self, X_ref, categorical, feature_names=None):
        X_ref = np.asarray(X_ref, dtype=float)
        d = X_ref.shape[1]
        names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(d)]
        cat = set(categorical or [])
        self.columns, self.names, self.source = [], [], []
        for j in range(d):
            if j in cat:
                for level in np.unique(X_ref[:, j]):
                    self.columns.append((j, float(level))); self.names.append(f"{names[j]} = {level:.6g}")
                    self.source.append(j)
            else:
                self.columns.append((j, None)); self.names.append(names[j]); self.source.append(j)
        self.d = d

    def transform(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.column_stack([X[:, j] if level is None else (X[:, j] == level).astype(float)
                                for j, level in self.columns])


def _rule(tree, z, names) -> list[str]:
    t = tree.tree_
    node, out = 0, []
    while t.children_left[node] != t.children_right[node]:
        f, thr = t.feature[node], t.threshold[node]
        if z[f] <= thr:
            out.append(f"{names[f]} <= {thr:.3f}"); node = t.children_left[node]
        else:
            out.append(f"{names[f]} > {thr:.3f}"); node = t.children_right[node]
    return out


class WAraucana:
    """use_weighting=False is variant V1 (unweighted Eq. (2)), True is V2 (local weights)."""

    def __init__(self, X_context, y_context, model, categorical=None, feature_names=None,
                 use_weighting=True, neighborhood_frac=0.05, max_depth=5, top_k=5, random_state=42,
                 broad_k=500, perm_repeats=5, weight_labels="model", scoring="f1"):
        self.X = np.asarray(X_context, dtype=float)
        self.y = np.asarray(y_context)
        self.model = model
        self.categorical = list(categorical or [])
        self.use_weighting = use_weighting
        self.n = max(20, int(neighborhood_frac * len(self.X)))
        self.m = minority_target(self.n, self.y)
        self.max_depth, self.top_k, self.random_state = max_depth, top_k, random_state
        self.broad_k, self.perm_repeats, self.scoring = broad_k, perm_repeats, scoring
        self.labels = np.asarray(model.predict(self.X))                 # black-box labels of the context
        self.weight_labels = self.labels if weight_labels == "model" else self.y
        self.encoder = OneHot(self.X, self.categorical, feature_names)

    def explain(self, x) -> dict:
        x = np.asarray(x, dtype=float).ravel()
        d = self.X.shape[1]
        weights, fallback = np.ones(d), False
        if self.use_weighting:
            imp = local_importances(self.model, self.X, self.weight_labels, x, self.categorical,
                                    self.broad_k, self.perm_repeats, self.random_state, self.scoring)
            weights, fallback = normalise_weights(imp)
        hood = surrogate_neighbourhood(mixed(self.X, x, self.categorical, w=weights), self.labels, self.n, self.m)
        base = {"weights": weights, "weights_fallback": fallback, "n_neighbours": self.n, "m": self.m,
                "expanded": hood["expanded"], "exhausted": hood["exhausted"]}
        if hood["index"] is None:
            return {**base, "explained": False, "reason": hood["reason"]}
        idx = hood["index"]
        Z, yz = self.encoder.transform(self.X[idx]), self.labels[idx]
        tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state).fit(Z, yz)
        imp = np.zeros(d)
        np.add.at(imp, self.encoder.source, tree.feature_importances_)   # back to the original columns
        top = [int(j) for j in np.argsort(-imp, kind="stable")[:self.top_k] if imp[j] > 0]
        rule = _rule(tree, self.encoder.transform(x)[0], self.encoder.names)
        return {**base, "explained": True, "index": idx, "neighbourhood_size": int(len(idx)),
                "fidelity_fit": float(np.mean(tree.predict(Z) == yz)), "rule": rule, "rule_length": len(rule),
                "tree_depth": int(tree.get_depth()), "n_internal_nodes": int(tree.tree_.node_count - tree.get_n_leaves()),
                "top_features": top, "surrogate": tree}

    def surrogate_predict(self, result: dict, X) -> np.ndarray:
        """Predictions of an explanation's tree on any rows (for fidelity on held-out rows)."""
        return result["surrogate"].predict(self.encoder.transform(X))
