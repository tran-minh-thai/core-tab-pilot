"""
Local rule surrogate.

WAraucana here is a REFERENCE REIMPLEMENTATION built from the method description: local
permutation feature importance over a broad neighbourhood -> feature weights for a weighted
Euclidean distance -> neighbour selection -> CART -> rules. The original implementation in
waraucana_orig.py is what reported results use; this class exists so the components can be
switched on and off independently.

Note on how C is used: the context set feeds INFERENCE only (labelling the neighbourhood).
It is not used to fit the surrogate, which keeps the target function unchanged while the
neighbourhood is generated.
"""
from __future__ import annotations
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance


def _sample_neighborhood(x, X_ref, n, rng, scale=1.0):
    """Draw a broad neighbourhood around x: Gaussian noise scaled by the per-feature
    standard deviation of X_ref."""
    x = np.asarray(x, dtype=float).ravel()
    sigma = np.std(np.asarray(X_ref, dtype=float), axis=0) + 1e-9
    noise = rng.normal(0.0, scale * sigma, size=(n, x.shape[0]))
    return x.reshape(1, -1) + noise


class LocalTreeSurrogate:
    """Control: a local tree with NO weighting (uniform neighbourhood)."""
    def __init__(self, n_neighborhood=500, max_depth=5, seed=0):
        self.n = n_neighborhood; self.max_depth = max_depth
        self.rng = np.random.default_rng(seed); self.tree_ = None

    def fit_explain(self, predict_fn, X_ref, x):
        Z = _sample_neighborhood(x, X_ref, self.n, self.rng)
        yb = (predict_fn(Z) >= 0.5).astype(int)
        tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=0)
        if len(np.unique(yb)) < 2:                      # single-class neighbourhood
            self.tree_ = None
            return {"tree": None, "Z": Z, "yb": yb, "degenerate": True}
        tree.fit(Z, yb)
        self.tree_ = tree
        return {"tree": tree, "Z": Z, "yb": yb, "degenerate": False}


class WAraucana:
    """
    Reference reimplementation of W-Araucana. Three components, each behind a flag so the
    V1-V4 ablations can be run:
      (i)   local permutation feature importance -> weights w
      (ii)  weighted Euclidean distance -> local neighbour selection
      (iii) SMOTE (optional; off in Phase 0)
    """
    def __init__(self, n_neighborhood=500, k_local=None, max_depth=5,
                 use_local_pfi=True, use_weighted_dist=True, use_smote=False,
                 n_perm=10, seed=0):
        self.n = n_neighborhood
        self.k_local = k_local or max(50, n_neighborhood // 5)
        self.max_depth = max_depth
        self.use_local_pfi = use_local_pfi
        self.use_weighted_dist = use_weighted_dist
        self.use_smote = use_smote
        self.n_perm = n_perm
        self.rng = np.random.default_rng(seed)
        self.tree_ = None
        self.weights_ = None

    def _local_pfi(self, Z, yb):
        """Weights = permutation importance of a helper RF fitted on (broad neighbourhood,
        black-box labels)."""
        if len(np.unique(yb)) < 2:
            return np.ones(Z.shape[1])
        rf = RandomForestClassifier(n_estimators=100, random_state=0)
        rf.fit(Z, yb)
        imp = permutation_importance(rf, Z, yb, n_repeats=self.n_perm,
                                     random_state=0).importances_mean
        w = np.clip(imp, 0, None)
        return w / w.sum() if w.sum() > 0 else np.ones(Z.shape[1]) / Z.shape[1]

    def fit_explain(self, predict_fn, X_ref, x):
        x = np.asarray(x, dtype=float).ravel()
        # 1. broad neighbourhood, labelled by the black box (C enters through predict_fn)
        Z = _sample_neighborhood(x, X_ref, self.n, self.rng)
        yb = (predict_fn(Z) >= 0.5).astype(int)
        if len(np.unique(yb)) < 2:
            self.tree_ = None
            return {"tree": None, "Z": Z, "yb": yb, "weights": None, "degenerate": True}

        # 2. local weights
        w = self._local_pfi(Z, yb) if self.use_local_pfi else np.ones(x.shape[0]) / x.shape[0]
        self.weights_ = w

        # 3. weighted Euclidean distance -> keep the k nearest neighbours of x
        if self.use_weighted_dist:
            d2 = (((Z - x) ** 2) * w).sum(axis=1)
        else:
            d2 = ((Z - x) ** 2).sum(axis=1)
        sel = np.argsort(d2)[: self.k_local]
        Zl, yl = Z[sel], yb[sel]

        # 4. optional SMOTE
        if self.use_smote and len(np.unique(yl)) == 2:
            try:
                from imblearn.over_sampling import SMOTE
                Zl, yl = SMOTE(random_state=0).fit_resample(Zl, yl)
            except Exception:
                pass

        # 5. local CART -> rules
        if len(np.unique(yl)) < 2:
            self.tree_ = None
            return {"tree": None, "Z": Zl, "yb": yl, "weights": w, "degenerate": True}
        tree = DecisionTreeClassifier(max_depth=self.max_depth, random_state=0)
        tree.fit(Zl, yl)
        self.tree_ = tree
        return {"tree": tree, "Z": Zl, "yb": yl, "weights": w, "degenerate": False}
