"""
The W-Araucana implementation used for reported Pilot B results, lifted unchanged from
this project's own Weighted_Araucana_Experiments notebook (the "The Explainers" and
"Main Experiment Loop" cells). The only edit is that the global config object and random
state were turned into explicit parameters so the code runs outside a notebook. The
algorithm itself is unmodified.

The "orig" in the module name distinguishes this from the reference reimplementation in
surrogate.py. It is not a transcription of any third party's released code; the Araucana
XAI approach that this builds on is due to its original authors.

Ablation map (as in the source notebook):
    V1:(F,F)   V2:(T,F)   V3:(F,T)   V4 = Weighted-Araucana:(T,T)
  use_weighting = weight features by importance inside the distance
  use_smote     = balance the surrogate neighbourhood with SMOTE before fitting

`model` is a fitted black box exposing .predict (and .score, for permutation_importance).
A TabPFNClassifier already fitted on a context C satisfies both, which is what makes the
surrogate true to the model rather than to the ground-truth labels.
"""
from __future__ import annotations
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.inspection import permutation_importance

try:
    from imblearn.over_sampling import SMOTE
except Exception:  # SMOTE is optional and is off in Phase 0
    SMOTE = None


# ---------- decision-tree rule / complexity helpers ----------
def extract_tree_rule(tree, x, feature_names):
    """Decision path followed by query instance x -> list of human-readable conditions."""
    t = tree.tree_
    node, conditions = 0, []
    while t.children_left[node] != t.children_right[node]:        # not a leaf
        f, thr = t.feature[node], t.threshold[node]
        if x[f] <= thr:
            conditions.append(f"{feature_names[f]} <= {thr:.3f}")
            node = t.children_left[node]
        else:
            conditions.append(f"{feature_names[f]} > {thr:.3f}")
            node = t.children_right[node]
    return conditions


def tree_complexity(tree):
    t = tree.tree_
    n_internal = int(t.node_count - tree.get_n_leaves())
    return {"tree_depth": int(tree.get_depth()), "n_internal_nodes": n_internal}


# ---------- Araucana / Weighted-Araucana ----------
class AraucanaExplainer:
    def __init__(self, X_train, model, feature_names,
                 use_weighting=False, use_smote=False,
                 neighborhood_frac=0.05, max_depth=5, top_k=5, random_state=42):
        self.X_train      = np.asarray(X_train)
        self.model        = model                     # the black box being explained
        self.feature_names= feature_names
        self.use_weighting= use_weighting
        self.use_smote    = use_smote
        self.n_neighbors  = max(20, int(neighborhood_frac * len(X_train)))
        self.max_depth    = max_depth
        self.top_k        = top_k
        self.random_state = random_state
        self.weights      = np.ones(self.X_train.shape[1])

    def set_weights(self, importances):
        w = np.clip(np.asarray(importances, dtype=float), 0, None)
        if w.sum() <= 0:
            w = np.ones_like(w)
        self.weights = w / w.mean()                   # mean-normalised

    def _distances(self, x):
        diff = self.X_train - x
        if self.use_weighting:
            return np.sqrt(np.sum(self.weights * diff ** 2, axis=1))
        return np.sqrt(np.sum(diff ** 2, axis=1))

    def explain(self, x):
        x = np.asarray(x, dtype=float).ravel()
        idx = np.argsort(self._distances(x))[:self.n_neighbors]
        X_local = self.X_train[idx]
        y_local = self.model.predict(X_local)                  # black-box labels are the target

        X_fit, y_fit, used_smote = X_local, y_local, False
        if self.use_smote and SMOTE is not None and len(np.unique(y_local)) > 1:
            counts = np.bincount(y_local.astype(int))
            minority = counts[counts > 0].min()
            if minority >= 2:
                try:
                    sm = SMOTE(random_state=self.random_state, k_neighbors=min(5, minority - 1))
                    X_fit, y_fit = sm.fit_resample(X_local, y_local)
                    used_smote = True
                except Exception:
                    X_fit, y_fit = X_local, y_local

        surrogate = DecisionTreeClassifier(max_depth=self.max_depth, random_state=self.random_state)
        if len(np.unique(y_fit)) < 2:                          # single-class neighbourhood
            return None
        surrogate.fit(X_fit, y_fit)

        fidelity = accuracy_score(y_local, surrogate.predict(X_local))
        rule = extract_tree_rule(surrogate, x, self.feature_names)
        comp = tree_complexity(surrogate)
        imp  = surrogate.feature_importances_
        top  = [int(i) for i in np.argsort(imp)[::-1][:self.top_k] if imp[i] > 0]
        return {"fidelity": float(fidelity), "rule": rule, "rule_length": len(rule),
                "tree_depth": comp["tree_depth"], "n_internal_nodes": comp["n_internal_nodes"],
                "top_features": top, "used_smote": used_smote, "surrogate": surrogate}


def compute_local_weights(model, X_pool, y_pool, x, k=500, perm_repeats=5, random_state=42):
    """
    Feature importance weights LOCAL to x:
    1) unweighted Euclidean distance from x to every row of X_pool;
    2) keep the k nearest rows (the broad neighbourhood; argpartition is O(n));
    3) permutation_importance over that broad neighbourhood.
    By default this scores against the TRUE labels y_pool. Pass
    y_pool = model.predict(X_pool) to get pure model reliance instead.
    """
    X_pool = np.asarray(X_pool); y_pool = np.asarray(y_pool)
    x = np.asarray(x, dtype=float).ravel()
    k = min(k, len(X_pool))
    dist = np.linalg.norm(X_pool - x, axis=1)
    broad_idx = np.argpartition(dist, k - 1)[:k]
    pi = permutation_importance(model, X_pool[broad_idx], y_pool[broad_idx],
                                n_repeats=perm_repeats, random_state=random_state)
    return pi.importances_mean
