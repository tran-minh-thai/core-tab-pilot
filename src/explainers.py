"""
Attribution explainers.

  - Main:      ShapiqTabPFNExplainer, wrapping the official tabpfn-extensions adapters for
               shapiq. Versions are pinned in requirements.txt and config.ENV.
  - Built-in:  SamplingShapleyExplainer, a self-contained permutation-sampling estimator
               used to exercise the pipeline without any external explainer installed.

EVERY explainer returns a vector phi in R^d for one query x under ONE fixed context C.
Which explainer is used is a frozen choice; SamplingShapley is for pipeline checks only.
"""
from __future__ import annotations
import numpy as np


class SamplingShapleyExplainer:
    """
    Model-agnostic Shapley value estimator based on permutation sampling
    (Strumbelj-Kononenko). A feature is made "absent" by substituting the value from a
    background sample. Self-contained with no external dependency, so it can serve as both
    the smoke-test explainer and a control.
    """
    def __init__(self, n_perm: int = 50, seed: int = 0):
        self.n_perm = n_perm
        self.rng = np.random.default_rng(seed)

    def attribute(self, predict_fn, X_background, x) -> np.ndarray:
        x = np.asarray(x, dtype=float).ravel()
        d = x.shape[0]
        Xb = np.asarray(X_background, dtype=float)
        phi = np.zeros(d)
        for _ in range(self.n_perm):
            base = Xb[self.rng.integers(len(Xb))].astype(float)  # one background sample
            perm = self.rng.permutation(d)
            z = base.copy()
            prev = float(predict_fn(z.reshape(1, -1))[0])
            for j in perm:
                z[j] = x[j]
                cur = float(predict_fn(z.reshape(1, -1))[0])
                phi[j] += (cur - prev)
                prev = cur
        return phi / self.n_perm


class ShapiqTabPFNExplainer:
    """
    Main explainer: a thin wrapper over tabpfn_extensions.interpretability.shapiq. One
    method per official adapter, each called with the adapter's own defaults for the
    approximator and the imputer:

        "impute"           get_tabpfn_imputation_explainer(model, data, ...)
                           masked features take a fill value from `data` (imputer
                           "baseline"); the KV cache applies.
        "recontextualize"  get_tabpfn_explainer(model, data, labels, ...)
                           TabPFN is re-fit on each coalition's columns; no KV cache.
        "inf"              get_tabpfn_inf_explainer(model, data, ...)
                           masked features are set to +inf; the model must be built with
                           PASSTHROUGH_INF. `data` is used only for its shape.

    Explained output: the adapters call shapiq's get_predict_function, which takes predict_logits when
    the model has it. TabPFNClassifier does, so the values explain the logit of class_index (default 1),
    NOT its probability; src/exact_shapley.py and src/rq1.py's exact paths explain the probability.

    First-order Shapley values: index="SV", max_order=1. explain(x=..., budget=...) returns
    InteractionValues; the d-dimensional vector is iv.get_n_order_values(1).

    One deliberate deviation from an adapter default, for "recontextualize" only: shapiq's
    TabPFNExplainer, given neither x_test nor empty_prediction, silently keeps the first 80%
    of `data` as the context, uses the last 20% to estimate the empty prediction, and re-fits
    the passed model on that 80%. That would shrink |C| behind the caller's back and leave
    the caller's estimator fitted on a different context. Passing x_test=data keeps the
    whole C as the context and estimates the empty prediction as the mean of f(.;C) over C.
    """
    def __init__(self, method: str = "impute", max_budget: int = 2048, class_index=None,
                 random_state: int | None = None, categorical_features=None, **kwargs):
        import config as C
        if method not in C.SHAP_REMOVAL_CHOICES:
            raise ValueError(f"unknown SHAP removal method {method!r}; "
                             f"choose one of {C.SHAP_REMOVAL_CHOICES}")
        self.method = method
        self.max_budget = max_budget
        self.class_index = class_index
        self.random_state = random_state
        # Indices of categorical columns. Only the imputation adapter uses them: shapiq's baseline
        # imputer then fills an absent categorical feature with its mode instead of the mean of
        # its codes. The other two paradigms never fill a value, so they do not take them.
        self.categorical_features = list(categorical_features) if categorical_features else None
        self.kwargs = kwargs
        self.last_approximator = None      # class name of the approximator actually used

    def _build(self, tabpfn_clf, X_context, y_context):
        from tabpfn_extensions.interpretability import shapiq as tx_shapiq
        data = np.asarray(X_context); labels = np.asarray(y_context)
        common = dict(index="SV", max_order=1, class_index=self.class_index,
                      random_state=self.random_state, **self.kwargs)
        if self.method == "recontextualize":
            common.setdefault("x_test", data)
            return tx_shapiq.get_tabpfn_explainer(model=tabpfn_clf, data=data, labels=labels,
                                                  **common)
        if self.method == "inf":
            return tx_shapiq.get_tabpfn_inf_explainer(model=tabpfn_clf, data=data, **common)
        if self.categorical_features:
            common["categorical_features"] = list(self.categorical_features)
        return tx_shapiq.get_tabpfn_imputation_explainer(model=tabpfn_clf, data=data, **common)

    def attribute(self, tabpfn_clf, X_context, y_context, x) -> np.ndarray:
        explainer = self._build(tabpfn_clf, X_context, y_context)
        approx = getattr(explainer, "approximator", None) or getattr(explainer, "_approximator", None)
        self.last_approximator = type(approx).__name__ if approx is not None else None
        d = np.asarray(X_context).shape[1]
        budget = min(2 ** d, self.max_budget)                 # cap the 2^d blow-up for large d
        iv = explainer.explain(x=np.asarray(x, dtype=float).ravel(), budget=budget)
        return np.asarray(iv.get_n_order_values(1)).ravel()

    def describe(self) -> dict:
        """Provenance of the explainer, written into the run manifest."""
        return {"shap_removal": self.method, "shap_max_budget": self.max_budget,
                "shap_index": "SV", "shap_approximator": self.last_approximator,
                "shap_categorical_features": self.categorical_features,
                "shap_adapter_overrides": ({"x_test": "context (whole C)"}
                                           if self.method == "recontextualize" else {})}
