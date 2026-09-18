"""
In-context model wrappers.

Key idea: for TabPFN, "fit" only loads the context set C, so f(.;C) is a FIXED function
x -> probability for each C. Wrapping it in a callable lets the explainer and the
surrogate share exactly the same object.

TabPFN is an external integration point. When it is not installed, SklearnContextModel
provides a stand-in so the pipeline can still be exercised.
"""
from __future__ import annotations
import numpy as np


class ContextModel:
    """Common interface for an in-context model held at a fixed C."""
    def fit_estimator(self, X_C, y_C):
        """Return an ESTIMATOR fitted on the context C, exposing
        .predict / .predict_proba / .score. Used by shapiq (get_tabpfn_*_explainer) and by
        the original W-Araucana code (permutation_importance)."""
        raise NotImplementedError

    def bind(self, X_C, y_C):
        """Return predict_fn(X) -> positive-class probability, for callers that want a
        plain function rather than an estimator."""
        est = self.fit_estimator(X_C, y_C)

        def predict_fn(X):
            proba = est.predict_proba(np.atleast_2d(X))
            return proba[:, 1] if proba.shape[1] > 1 else proba.ravel()
        return predict_fn


class TabPFNContextModel(ContextModel):
    """TabPFN v2, the main integration point. Pin the version in config.ENV."""
    def __init__(self, fit_mode="fit_with_cache", keep_cache_on_device=True, **kwargs):
        # The KV cache is required so that imputation-based SHAP (Pilot A) and the repeated
        # predict calls inside permutation_importance (Pilot B) do not re-encode the context
        # on every call.
        self.fit_mode = fit_mode
        self.keep_cache_on_device = keep_cache_on_device
        self.kwargs = kwargs
        self._cls = None

    def _lazy(self):
        if self._cls is None:
            from tabpfn import TabPFNClassifier  # noqa
            self._cls = TabPFNClassifier
        return self._cls

    def fit_estimator(self, X_C, y_C):
        Cls = self._lazy()
        kw = dict(self.kwargs)
        if self.fit_mode is not None:
            kw.setdefault("fit_mode", self.fit_mode)
        clf = Cls(**kw)
        clf.fit(np.asarray(X_C), np.asarray(y_C))
        if self.keep_cache_on_device:
            try:
                clf.executor_.keep_cache_on_device = True   # keep the cache on the GPU
            except Exception:
                pass
        return clf


class SklearnContextModel(ContextModel):
    """Black-box stand-in for the smoke test (RandomForest). NOT used for reported results."""
    def __init__(self, estimator_factory=None):
        if estimator_factory is None:
            from sklearn.ensemble import RandomForestClassifier
            estimator_factory = lambda: RandomForestClassifier(n_estimators=100, random_state=0)
        self.factory = estimator_factory

    def fit_estimator(self, X_C, y_C):
        clf = self.factory()
        clf.fit(np.asarray(X_C), np.asarray(y_C))
        return clf
