"""
Attribution explainers.

  - Main:      ShapiqTabPFNExplainer, wrapping the official shapiq integration for TabPFN.
               Pin its version before producing reported numbers.
  - Fallback:  KernelSHAP-style baselines.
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
    Main explainer: a thin wrapper over tabpfn_extensions.interpretability.shapiq, written
    against the signatures that library actually exposes:

        get_tabpfn_explainer(model, data, labels, index="k-SII", max_order=2, class_index=None, ...)
            -> remove-and-recontextualize; TabPFN is refitted on each feature subset, so the
               context really does change
        get_tabpfn_imputation_explainer(model, data, index="k-SII", max_order=2, imputer="baseline", ...)
            -> imputation-based; reuses the KV cache and is considerably faster

    For first-order (per-feature) Shapley values use index="SV", max_order=1.
    explain(x=..., budget=...) returns InteractionValues; the d-dimensional vector is
    obtained with iv.get_n_order_values(1).

    method: "impute" (default, fast) | "recontextualize" (matches the change-of-context
    semantics exactly, but is expensive).
    """
    def __init__(self, method: str = "impute", max_budget: int = 2048, class_index=None,
                 random_state: int | None = None, **kwargs):
        self.method = method
        self.max_budget = max_budget
        self.class_index = class_index
        self.random_state = random_state
        self.kwargs = kwargs

    def _build(self, tabpfn_clf, X_context, y_context):
        from tabpfn_extensions.interpretability import shapiq as tx_shapiq
        data = np.asarray(X_context); labels = np.asarray(y_context)
        if self.method == "recontextualize":
            return tx_shapiq.get_tabpfn_explainer(
                model=tabpfn_clf, data=data, labels=labels, index="SV", max_order=1,
                class_index=self.class_index, random_state=self.random_state, **self.kwargs)
        return tx_shapiq.get_tabpfn_imputation_explainer(
            model=tabpfn_clf, data=data, index="SV", max_order=1,
            class_index=self.class_index, random_state=self.random_state, **self.kwargs)

    def attribute(self, tabpfn_clf, X_context, y_context, x) -> np.ndarray:
        explainer = self._build(tabpfn_clf, X_context, y_context)
        d = np.asarray(X_context).shape[1]
        budget = min(2 ** d, self.max_budget)                 # cap the 2^d blow-up for large d
        iv = explainer.explain(x=np.asarray(x, dtype=float).ravel(), budget=budget)
        return np.asarray(iv.get_n_order_values(1)).ravel()
