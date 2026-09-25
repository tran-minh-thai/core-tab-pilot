"""
Shared computation core for Pilot A (explanation stability) and Pilot B (surrogate
fidelity). Keeping it separate from the orchestration scripts means the smoke test and the
real pilot go through exactly the same code path, so they cannot drift apart.
"""
from __future__ import annotations
import numpy as np

from src import metrics as M
from src.context import make_resamples, resample_context
from src.surrogate import _sample_neighborhood
from src.waraucana_orig import AraucanaExplainer, compute_local_weights
from src.batched_permutation import compute_local_weights_batched
import config as C


# ---------- Pilot A: explanation stability under context resampling ----------
def stability_per_query(run_context, X_pool, y_pool, x, frac, m_resamples, seed):
    """
    run_context(X_C, y_C, x) -> (phi: d-vector, prob: positive-class probability) under one C.
    Draws M context sets, collects the attributions and predictions, and returns the
    stability metrics for ONE query.
    """
    resamples = make_resamples(X_pool, y_pool, frac, m_resamples, seed,
                               stratified=C.CONTEXT_STRATIFIED)
    attrs, probs = [], []
    for X_C, y_C in resamples:
        phi, prob = run_context(X_C, y_C, x)
        attrs.append(np.asarray(phi, dtype=float)); probs.append(float(prob))
    attrs = np.vstack(attrs); probs = np.asarray(probs)
    pred = M.prediction_instability(probs)
    return {
        "instability": M.instability(attrs),          # 1 - Kendall's W (primary measure)
        "top5_jaccard": M.top_k_jaccard(attrs, C.TOP_K),
        "cosine_dispersion": M.cosine_dispersion(attrs),
        "pred_instability": pred["flip_rate"],        # control (coarse)
        "pred_prob_var": pred["prob_var"],
        "pred_prob_std": pred["prob_std"],            # control (fine)
        "query_confidence": pred["confidence"],       # diagnostic: confident or near-boundary
    }


def stability_dataset(run_context, X_pool, y_pool, queries, frac, m_resamples, seed):
    """Median over queries for ONE dataset at ONE |C| level."""
    rows = [stability_per_query(run_context, X_pool, y_pool, x, frac, m_resamples, seed)
            for x in queries]
    keys = rows[0].keys()
    return {k: float(np.nanmedian([r[k] for r in rows])) for k in keys}


# ---------- Pilot B: local rule surrogate fidelity ----------
def fidelity_per_query(predict_fn, surrogate, X_ref, x, eval_n=500, seed=0):
    """
    Fit the surrogate around x (C is fixed and already bound into predict_fn), then measure
    local fidelity on a SEPARATE held-out neighbourhood, plus the rule complexity, for ONE
    query.
    """
    out = surrogate.fit_explain(predict_fn, X_ref, x)
    if out.get("degenerate") or out.get("tree") is None:
        return None
    tree = out["tree"]
    rng = np.random.default_rng(seed + 777)
    Z_eval = _sample_neighborhood(x, X_ref, eval_n, rng)
    s = tree.predict(Z_eval)
    b = (predict_fn(Z_eval) >= 0.5).astype(int)
    res = {"fidelity": M.local_fidelity(s, b)}
    res.update(M.rule_complexity(tree))
    return res


def _median_with_counts(rows, keys, n_queries):
    """Median over the non-degenerate queries, always reported with its denominator.

    A query whose neighbourhood holds a single class yields no surrogate. Those queries are
    excluded from the median (the repository's handling), but they are COUNTED: a median
    over 3 of 15 queries must not read like a median over 15, and a dataset on which every
    query is degenerate must still appear, with NaN metrics, instead of vanishing.
    """
    out = {k: (float(np.nanmedian([r[k] for r in rows])) if rows else float("nan"))
           for k in keys}
    out["n_queries"] = int(n_queries)
    out["n_used"] = int(len(rows))
    out["n_degenerate"] = int(n_queries - len(rows))
    return out


def fidelity_dataset(model, surrogate_factory, X_pool, y_pool, queries, seed):
    """C is the whole pool, bound once. Median over queries for ONE dataset."""
    predict_fn = model.bind(X_pool, y_pool)
    rows = []
    for x in queries:
        r = fidelity_per_query(predict_fn, surrogate_factory(), X_pool, x, seed=seed)
        if r is not None:
            rows.append(r)
    keys = ["fidelity", "depth", "n_leaves", "n_internal"]
    return _median_with_counts(rows, keys, len(queries))


# ---------- Fixed-context control: explainer noise on its own ----------
def explainer_noise_dataset(model, attribute_seeded, X_pool, y_pool, queries, k_explainer):
    """
    Hold C FIXED (the whole pool, estimator fitted ONCE) and run the explainer k times with
    DIFFERENT seeds. The resulting instability is caused only by the explainer's own
    approximation noise, not by any change of context.

    attribute_seeded(est, X_C, y_C, x, j) -> phi for explainer seed j. Median over queries.

    Compare this against 'instability' measured under context resampling: when the
    explainer noise is much smaller, the context effect is real; when the two are
    comparable, the signal is confounded by explainer noise.
    """
    est = model.fit_estimator(X_pool, y_pool)          # fixed C
    rows = []
    for x in queries:
        attrs = np.vstack([attribute_seeded(est, X_pool, y_pool, x, j) for j in range(k_explainer)])
        rows.append({"explainer_instability": M.instability(attrs),
                     "explainer_top5_jaccard": M.top_k_jaccard(attrs, C.TOP_K)})
    keys = rows[0].keys()
    return {k: float(np.nanmedian([r[k] for r in rows])) for k in keys}


# ---------- Size of the BROAD neighbourhood used for the local weights ----------
def weight_neighborhood_k(n_context):
    """
    k = clip(LOCAL_NBHD_FRAC*|C|, LOCAL_NBHD_MIN, N_NEIGHBORHOOD)  when WEIGHT_SCOPE='local'
    k = |C|                                                        when WEIGHT_SCOPE='global'

    A constant k of 300 or 500 covered 20-100% of |C| on the smaller CC18 datasets, which
    turned the "local" permutation importance into a global one.
    """
    if C.WEIGHT_SCOPE == "global":
        return int(n_context)
    k = int(round(C.LOCAL_NBHD_FRAC * n_context))
    return int(max(C.LOCAL_NBHD_MIN, min(k, C.N_NEIGHBORHOOD, n_context)))


# ---------- Pilot B using the original W-Araucana implementation ----------
def waraucana_orig_dataset(model, X_pool, y_pool, queries, feature_names,
                           use_weighting, use_smote, seed, frac=1.0):
    """
    Runs AraucanaExplainer together with compute_local_weights.

    frac < 1.0 makes C a stratified subset of the pool at that size, which sweeps |C|. With
    a smaller |C| the function f(.;C) is harder to approximate, so surrogate fidelity drops
    and any advantage from weighting becomes visible instead of saturating at 1.0.

    use_weighting / use_smote select the ablation: V1(F,F) V2(T,F) V3(F,T) V4(T,T).
    """
    if frac < 1.0:
        X_C, y_C = resample_context(X_pool, y_pool, frac,
                                    np.random.default_rng(seed), stratified=True, bootstrap=False)
    else:
        X_C, y_C = X_pool, y_pool
    est = model.fit_estimator(X_C, y_C)                # black box held fixed at this |C|
    X_pool, y_pool = X_C, y_C                          # neighbours are chosen inside C
    k_weight = weight_neighborhood_k(len(y_C))         # broad neighbourhood scales with |C|
    rows = []
    for x in queries:
        expl = AraucanaExplainer(
            X_pool, est, feature_names,
            use_weighting=use_weighting, use_smote=use_smote,
            neighborhood_frac=C.NEIGHBORHOOD_FRAC, max_depth=C.SURROGATE_MAX_DEPTH,
            top_k=C.SURROGATE_TOP_K, random_state=seed)
        if use_weighting:
            # Label source ablation: 'model' scores model reliance (true to the model, which
            # is what fidelity is about); 'ground_truth' reproduces the original behaviour.
            y_for_w = y_pool if C.WA_LABEL_SOURCE == "ground_truth" else est.predict(X_pool)
            weights_fn = (compute_local_weights_batched if C.WA_BATCHED_PERMUTATION
                          else compute_local_weights)          # identical values, fewer calls
            w = weights_fn(est, X_pool, y_for_w, x,
                                      k=k_weight, perm_repeats=C.N_PERM_REPEATS,
                                      random_state=seed)
            expl.set_weights(w)
        res = expl.explain(x)          # None = single-class neighbourhood (algorithm unchanged)
        if res is not None:
            rows.append(res)
    keys = ["fidelity", "rule_length", "tree_depth", "n_internal_nodes"]
    out = _median_with_counts(rows, keys, len(queries))
    out["_k_weight"] = int(k_weight); out["_n_context"] = int(len(y_C))   # weighting provenance
    return out


# ---------- Query selection ----------
def pick_queries(X, y, n_queries, seed, mode="random", model=None, X_pool=None, y_pool=None):
    """
    mode='random'   : uniform random selection (default).
    mode='boundary' : the queries closest to the decision boundary (smallest |p-0.5|). This
                      stress-tests the decoupling claim: if the prediction is unstable here
                      and the explanation is still MORE unstable, the argument is stronger.
                      Requires model plus (X_pool, y_pool) to compute the confidences.
    """
    n = min(n_queries, len(X))
    if mode == "boundary" and model is not None:
        est = model.fit_estimator(X_pool, y_pool)
        p = est.predict_proba(np.asarray(X))[:, 1]
        idx = np.argsort(np.abs(p - 0.5))[:n]          # nearest the boundary
        return X[idx]
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=n, replace=False)
    return X[idx]
