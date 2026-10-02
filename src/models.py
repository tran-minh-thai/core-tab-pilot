"""
In-context model wrappers.

Key idea: for TabPFN, "fit" only loads the context set C, so f(.;C) is a FIXED function
x -> probability for each C. Wrapping it in a callable lets the explainer and the
surrogate share exactly the same object.

TabPFN is an external integration point. When it is not installed, SklearnContextModel
provides a stand-in so the pipeline can still be exercised.
"""
from __future__ import annotations
import os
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

    def describe(self) -> dict:
        """Provenance of the model, written into the run manifest."""
        return {"model": type(self).__name__}


class TabPFNContextModel(ContextModel):
    """TabPFN with its weights selected explicitly (config.TABPFN_MODEL_VERSION).

    The package default is never used: it changes between tabpfn releases, and a run that
    silently loaded different weights would still produce plausible numbers. The checkpoint
    the version resolves to is compared with config.TABPFN_CHECKPOINT before every fit.
    """
    def __init__(self, model_version=None, checkpoint=None, fit_mode="fit_with_cache",
                 keep_cache_on_device=True, passthrough_inf=False, categorical_features_indices=None,
                 inference_precision=None, freeze_column_types=None, fingerprint=None, **kwargs):
        import config as C
        self.model_version = model_version or C.TABPFN_MODEL_VERSION
        self.inference_precision = inference_precision or C.TABPFN_INFERENCE_PRECISION
        self.freeze_column_types = (C.TABPFN_FREEZE_COLUMN_TYPES if freeze_column_types is None
                                    else bool(freeze_column_types))
        self.fingerprint = C.TABPFN_FINGERPRINT if fingerprint is None else bool(fingerprint)
        if self.inference_precision not in C.TABPFN_PRECISION_CHOICES:
            raise ValueError(f"unknown inference precision {self.inference_precision!r}; "
                             f"choose one of {C.TABPFN_PRECISION_CHOICES}")
        self.checkpoint = checkpoint or C.TABPFN_CHECKPOINT
        # The KV cache is required so that imputation-based SHAP (Pilot A) and the repeated
        # predict calls inside permutation_importance (Pilot B) do not re-encode the context
        # on every call.
        self.fit_mode = fit_mode
        self.keep_cache_on_device = keep_cache_on_device
        self.passthrough_inf = passthrough_inf       # required by the "inf" SHAP adapter
        # Declared categorical columns. Left to None, TabPFN infers them from each context it is
        # fitted on, so the same column could be treated differently in contexts of different
        # sizes; declaring them keeps the treatment fixed across contexts.
        self.categorical_features_indices = (list(categorical_features_indices)
                                             if categorical_features_indices else None)
        self.kwargs = kwargs

    def build_classifier(self):
        """Construct an unfitted TabPFNClassifier for the pinned weights. Raises if the
        checkpoint that the version resolves to is not the pinned one."""
        from tabpfn import TabPFNClassifier
        from tabpfn.constants import ModelVersion
        kw = dict(self.kwargs)
        if self.fit_mode is not None:
            kw.setdefault("fit_mode", self.fit_mode)
        kw.setdefault("keep_cache_on_device", self.keep_cache_on_device)
        kw.setdefault("inference_precision", self._torch_precision())
        if self.categorical_features_indices:
            kw.setdefault("categorical_features_indices", list(self.categorical_features_indices))
        cfg = dict(kw.pop("inference_config", None) or {})
        if self.passthrough_inf:
            cfg["PASSTHROUGH_INF"] = True
        if self.freeze_column_types:
            # No numeric column is re-typed from the context (inference needs more rows than
            # any context has), and every declared column is taken as categorical whatever its
            # number of values: the declared list is the whole typing.
            cfg["MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE"] = 10 ** 9
            cfg["MAX_UNIQUE_FOR_CATEGORICAL_FEATURES"] = 10 ** 9
        if not self.fingerprint:
            cfg["FINGERPRINT_FEATURE"] = False             # TabPFN's row-hash column, on by default
        if cfg:
            kw["inference_config"] = cfg
        clf = TabPFNClassifier.create_default_for_version(ModelVersion(self.model_version), **kw)
        resolved = os.path.basename(str(clf.model_path))
        if resolved != self.checkpoint:
            raise RuntimeError(
                f"TabPFN checkpoint mismatch: model_version={self.model_version!r} resolves "
                f"to {resolved!r}, but config.TABPFN_CHECKPOINT={self.checkpoint!r}. Change "
                f"config deliberately (with a deviation-log entry) instead of running on "
                f"different weights.")
        return clf

    def _torch_precision(self):
        """The value TabPFNClassifier takes: a torch dtype forces that precision (no autocast)."""
        if self.inference_precision == "float32":
            import torch
            return torch.float32
        return self.inference_precision                  # "autocast" or "auto"

    def fit_estimator(self, X_C, y_C):
        clf = self.build_classifier()
        clf.fit(np.asarray(X_C), np.asarray(y_C))
        if self.keep_cache_on_device:
            try:
                clf.executor_.keep_cache_on_device = True   # keep the cache on the GPU
            except Exception:
                pass
        return clf

    def describe(self) -> dict:
        return {"model": "TabPFNClassifier", "tabpfn_model_version": self.model_version,
                "tabpfn_checkpoint": self.checkpoint, "fit_mode": self.fit_mode,
                "passthrough_inf": self.passthrough_inf,
                "categorical_features_indices": self.categorical_features_indices,
                "inference_precision": self.inference_precision,
                "freeze_column_types": self.freeze_column_types, "fingerprint": self.fingerprint}


def resolved_fingerprint(est):
    """Whether a fitted TabPFN estimator adds the fingerprint column, as TabPFN resolved its config
    (None for a stand-in model)."""
    cfg = getattr(est, "inference_config_", None)
    return None if cfg is None else bool(cfg.FINGERPRINT_FEATURE)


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


def model_categorical(est):
    """Indices of the columns the fitted TabPFN treats as categorical, or None when the estimator
    does not expose its feature schema (any non-TabPFN stand-in)."""
    schema = getattr(est, "inferred_feature_schema_", None)
    if schema is None:
        return None
    return [i for i, f in enumerate(schema.features) if getattr(f.modality, "name", "") == "CATEGORICAL"]
