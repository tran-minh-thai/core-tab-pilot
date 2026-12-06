"""
Two classifiers that depend on their context only through its empirical distribution P_C, the
assumption (A0) of the first-order law. They are the positive check of the law: TabPFN fails (A0),
these two satisfy it by construction, so the law's registered tests can be run on them.

  NadarayaWatson     one pure attention block over the context rows, no positional code and no
                     extra rows: p(y | x) = sum_i w_i(x) 1[y_i = y],
                     w_i(x) = softmax_i(-||x - x_i||^2 / (2 h^2)). The bandwidth h is the median
                     pairwise distance over the whole training pool (median heuristic), computed
                     once per (dataset, seed) and kept for every context.
  MeanLossLogistic   logistic regression minimising (1/k) sum_i loss(w; x_i, y_i) + lam ||w||^2
                     (intercept not penalised), lam = 1 / (2 n_pool) fixed for every context; at
                     k = n_pool this is scikit-learn's C = 1. Solved by damped Newton steps to a
                     gradient norm below NEWTON_TOL.

Doubling every context row leaves both outputs unchanged (the weights and the mean loss are the
same), and so does reordering the rows. Anything taken from the context other than through P_C
breaks this: a bandwidth that depends on the context size k, a C fixed on the summed loss, a
median distance over the context rows.

Shared preprocessing (PoolPreprocessor), fixed on the training pool, never on a context: the
numeric columns are used as split_table left them (standardised with the training-part
statistics), the categorical columns are one-hot encoded over the values the pool has (a value
the pool does not have encodes to all zeros). The categorical list is the frozen list the TabPFN
runs use, so that the Shapley baseline (mode of a categorical column, mean otherwise) is the same.

Every estimator exposes classes_ = [0, 1] and predict_proba, as the RQ1 code expects.
"""
from __future__ import annotations
import numpy as np
from scipy.spatial.distance import pdist

NEWTON_TOL = 1e-11
NEWTON_MAX_ITER = 100


class PoolPreprocessor:
    def __init__(self, X_pool, categorical):
        X_pool = np.asarray(X_pool, dtype=float)
        self.d = X_pool.shape[1]
        self.categorical = sorted(categorical or ())
        self.numeric = [j for j in range(self.d) if j not in set(self.categorical)]
        self.levels = {j: np.unique(X_pool[:, j]) for j in self.categorical}
        self.width = len(self.numeric) + sum(len(v) for v in self.levels.values())

    def transform(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if X.shape[1] != self.d:
            raise ValueError(f"expected {self.d} columns, got {X.shape[1]}")
        parts = [X[:, self.numeric]]
        for j in self.categorical:
            parts.append((X[:, [j]] == self.levels[j][None, :]).astype(float))
        return np.hstack(parts)


def median_bandwidth(Z_pool) -> float:
    """Median pairwise Euclidean distance over the rows of the (preprocessed) training pool."""
    h = float(np.median(pdist(np.asarray(Z_pool, dtype=float))))
    if not h > 0:
        raise ValueError("the median pairwise distance of the pool is 0; no bandwidth can be set")
    return h


class _Binary:
    classes_ = np.array([0, 1])

    def _check(self, y):
        y = np.asarray(y)
        if not set(np.unique(y)) <= {0, 1}:
            raise ValueError(f"expected labels 0 and 1, got {np.unique(y).tolist()}")
        return y.astype(float)

    def predict_proba(self, X) -> np.ndarray:
        p = self._positive(self.prep.transform(X))
        return np.column_stack([1 - p, p])


class NadarayaWatson(_Binary):
    def __init__(self, prep: PoolPreprocessor, h: float):
        self.prep, self.h = prep, float(h)

    def fit(self, X, y):
        self.Z_ = self.prep.transform(X)
        self.y_ = self._check(y)
        self.zz_ = (self.Z_ ** 2).sum(axis=1)
        return self

    def _positive(self, Q) -> np.ndarray:
        d2 = (Q ** 2).sum(axis=1)[:, None] + self.zz_[None, :] - 2.0 * Q @ self.Z_.T
        logits = -np.maximum(d2, 0.0) / (2.0 * self.h ** 2)
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return (w @ self.y_) / w.sum(axis=1)


class MeanLossLogistic(_Binary):
    def __init__(self, prep: PoolPreprocessor, n_pool: int, tol: float = NEWTON_TOL,
                 max_iter: int = NEWTON_MAX_ITER):
        self.prep, self.lam, self.tol, self.max_iter = prep, 1.0 / (2.0 * n_pool), tol, max_iter

    @staticmethod
    def _sigmoid(t):
        return np.exp(-np.logaddexp(0.0, -t))

    def _objective(self, A, y, beta, pen):
        eta = A @ beta
        return float(np.mean(np.logaddexp(0.0, eta) - y * eta) + self.lam * (pen * beta) @ beta)

    def fit(self, X, y):
        y = self._check(y)
        A = np.hstack([self.prep.transform(X), np.ones((len(y), 1))])
        k, p = A.shape
        pen = np.ones(p); pen[-1] = 0.0                   # the intercept is not penalised
        beta = np.zeros(p)
        obj = self._objective(A, y, beta, pen)
        self.converged_, self.n_iter_ = False, 0
        for it in range(1, self.max_iter + 1):
            mu = self._sigmoid(A @ beta)
            grad = A.T @ (mu - y) / k + 2.0 * self.lam * pen * beta
            self.n_iter_ = it
            if np.abs(grad).max() < self.tol:
                self.converged_ = True
                break
            H = (A * (mu * (1 - mu))[:, None]).T @ A / k + np.diag(2.0 * self.lam * pen)
            step = np.linalg.solve(H, grad)
            t = 1.0
            while True:                                   # backtracking on the objective
                new = self._objective(A, y, beta - t * step, pen)
                if new <= obj or t < 1e-12:
                    break
                t /= 2
            beta, obj = beta - t * step, new
        self.coef_, self.intercept_ = beta[:-1], beta[-1]
        return self

    def _positive(self, Q) -> np.ndarray:
        return self._sigmoid(Q @ self.coef_ + self.intercept_)


class PoolModel:
    """ContextModel for the RQ1 code: fit_estimator(X_C, y_C) -> a fitted estimator. The
    preprocessing and the bandwidth or penalty come from the training pool given here."""
    KINDS = ("nw", "logreg")

    def __init__(self, kind: str, X_pool, categorical):
        if kind not in self.KINDS:
            raise ValueError(f"unknown model kind {kind!r}; choose one of {self.KINDS}")
        self.kind = kind
        self.prep = PoolPreprocessor(X_pool, categorical)
        self.n_pool = len(X_pool)
        self.h = median_bandwidth(self.prep.transform(X_pool)) if kind == "nw" else None

    def fit_estimator(self, X_C, y_C):
        est = (NadarayaWatson(self.prep, self.h) if self.kind == "nw"
               else MeanLossLogistic(self.prep, self.n_pool))
        return est.fit(X_C, y_C)

    def describe(self) -> dict:
        return {"model": self.kind, "bandwidth_h": self.h, "lambda": 1 / (2 * self.n_pool) if self.kind == "logreg" else None,
                "n_pool": self.n_pool, "encoded_width": self.prep.width,
                "categorical": self.prep.categorical}
