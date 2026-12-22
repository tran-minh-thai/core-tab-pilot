"""
The registered hypotheses of the RQ1 campaign, evaluated on the per-query rows of the analysis.
The decision rules are the ones registered before the campaign; their thresholds are the
constants below and must not change after the campaign has started.

Every measure is first averaged per (dataset, condition) over all seeds and queries (and per
(dataset, seed, condition) where a rule is stated per seed). The unit of inference is the
dataset: queries of one seed share their contexts, and seeds of one dataset share its table.

  H1  size: instability falls as the context grows       Page's trend test over the datasets
  H2  class ratio at the reference size: instability rises as the minority share falls  (Page)
      H1 and H2 are corrected together by Holm at ALPHA.
  H3  decomposition: the model part's share exceeds SHARE_MIN in every (exact dataset, seed)
  H4  label control: Q = (1 - rho_bar same label) / (1 - rho_bar) >= Q_MIN in every dataset
  H5  explainer control: E = (1 - rho_bar explainer) / (1 - rho_bar at the reference size)
      <= E_MAX per approximate dataset ("separable")
  H6  bootstrap: W(reference) <= W(bootstrap) <= W(largest size), counted per (dataset, seed)
  L1a first-order law: the curvature ratio R = (D_small - D_ref) / (D_ref - D_large) of the
      Kendall distance is nearer the value of D linear in sqrt((1 - f)/f) than of D linear in
      (1 - f)/f, in more datasets than chance allows (one-sided sign test at ALPHA)
  L1b D(bootstrap) / D(reference), reported per dataset (no decision)
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, page_trend_test

ALPHA = 0.05
SHARE_MIN = 0.5
Q_MIN = 0.8
E_MAX = 0.5


def _mean(rows, key):
    v = np.array([r[key] for r in rows if key in r], dtype=float)
    v = v[np.isfinite(v)]
    return (float(v.mean()) if v.size else float("nan")), int(v.size)


def _by(rows, *keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return out


def dataset_means(rows, metric) -> dict:
    """{(dataset, condition): mean of metric over every seed and query}."""
    return {k: _mean(rs, metric)[0] for k, rs in _by(rows, "dataset_id", "condition").items()}


def _with_derived(rows):
    """Rows with 1 - rho_bar added, for the robustness trend tests."""
    out = []
    for r in rows:
        r = dict(r)
        if "rho_bar" in r:
            r["one_minus_rho"] = 1 - r["rho_bar"]
        out.append(r)
    return out


def holm(pvalues: dict) -> dict:
    """Holm-adjusted p-values, monotone in the order of the raw ones."""
    order = sorted(pvalues, key=lambda k: pvalues[k])
    m, running, out = len(order), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvalues[k]))
        out[k] = running
    return out


def trend(rows, conditions: list[str], metric: str, datasets=None) -> dict:
    """Page's test that metric increases along `conditions`, one block per dataset that has all
    of them; with how many datasets, and how many (dataset, seed) cells, follow the order strictly."""
    means = dataset_means(rows, metric)
    ids = sorted({r["dataset_id"] for r in rows if datasets is None or r["dataset_id"] in datasets})
    blocks = [d for d in ids if all(np.isfinite(means.get((d, c), np.nan)) for c in conditions)]
    out = {"conditions": conditions, "metric": metric, "n_blocks": len(blocks), "datasets": blocks}
    if len(blocks) < 2:
        return {**out, "L": None, "p": None, "note": "fewer than two datasets have every condition"}
    data = np.array([[means[(d, c)] for c in conditions] for d in blocks])
    res = page_trend_test(data, predicted_ranks=list(range(1, len(conditions) + 1)))
    ordered = [d for d, row in zip(blocks, data) if np.all(np.diff(row) > 0)]
    cells = {k: _mean(rs, metric)[0] for k, rs in _by(rows, "dataset_id", "seed", "condition").items()}
    seeds = {}
    for d in blocks:
        ss = sorted({s for (dd, s, _) in cells if dd == d})
        ok = sum(1 for s in ss if np.all(np.diff([cells.get((d, s, c), np.nan) for c in conditions]) > 0))
        seeds[str(d)] = f"{ok}/{len(ss)}"
    return {**out, "L": float(res.statistic), "p": float(res.pvalue), "method": res.method,
            "datasets_in_order": f"{len(ordered)}/{len(blocks)}", "seeds_in_order": seeds}


def _r_law(alpha, x):
    """Curvature ratio when D = D0 + c * x(f)^alpha, x = (x_small, x_ref, x_large)."""
    a = [v ** alpha for v in x]
    return (a[0] - a[1]) / (a[1] - a[2])


def first_order_law(rows, small: str, ref: str, large: str, fracs: tuple, bootstrap: str | None) -> dict:
    x = [(1 - f) / f for f in fracs]
    r_sd, r_var = _r_law(0.5, x), _r_law(1.0, x)
    cut = (r_sd + r_var) / 2
    D = dataset_means(rows, "kendall_distance")
    per, near_sd = {}, 0
    for d in sorted({r["dataset_id"] for r in rows}):
        v = [D.get((d, c), np.nan) for c in (small, ref, large)]
        if not (np.all(np.isfinite(v)) and v[0] > v[1] > v[2]):
            per[str(d)] = {"D": v, "eligible": False}
            continue
        R = (v[0] - v[1]) / (v[1] - v[2])
        lo, hi = 1e-3, 5.0
        alpha = brentq(lambda a: _r_law(a, x) - R, lo, hi) if (_r_law(lo, x) - R) * (_r_law(hi, x) - R) < 0 else float("nan")
        per[str(d)] = {"D": v, "eligible": True, "R": R, "alpha": alpha, "nearer_sqrt_law": R < cut}
        near_sd += R < cut
    n = sum(1 for p in per.values() if p["eligible"])
    test = binomtest(near_sd, n, 0.5, alternative="greater") if n else None
    alphas = [p["alpha"] for p in per.values() if p.get("eligible") and np.isfinite(p["alpha"])]
    out = {"R_sqrt_law": r_sd, "R_variance_law": r_var, "cut": cut, "eligible": n,
           "nearer_sqrt_law": near_sd, "p": float(test.pvalue) if test else None,
           "supported": bool(test is not None and test.pvalue <= ALPHA),
           "alpha_median": float(np.median(alphas)) if alphas else None,
           "alpha_range": [float(min(alphas)), float(max(alphas))] if alphas else None, "datasets": per}
    if bootstrap:
        out["bootstrap_over_reference"] = {str(d): D[(d, bootstrap)] / D[(d, ref)]
                                           for d in sorted({r["dataset_id"] for r in rows})
                                           if (d, bootstrap) in D and D.get((d, ref), 0) > 0}
    return out


def evaluate(rows: list[dict], size_conditions: list[str], fracs: tuple, ratio_conditions: list[str],
             reference: str, bootstrap: str = "bootstrap-1.00", explainer: str = "explainer") -> dict:
    """size_conditions from the smallest context to the largest; ratio_conditions from the
    mildest minority reduction to the strongest; reference is the reference size condition."""
    rows = _with_derived(rows)
    res = {"thresholds": {"alpha": ALPHA, "share_min": SHARE_MIN, "q_min": Q_MIN, "e_max": E_MAX}}
    rising_size = list(reversed(size_conditions))                 # instability rises as the size falls
    rising_ratio = [reference] + list(ratio_conditions)
    res["H1"] = trend(rows, rising_size, "instability")
    res["H2"] = trend(rows, rising_ratio, "instability")
    tested = {h: res[h]["p"] for h in ("H1", "H2") if res[h]["p"] is not None}
    adj = holm(tested)
    for h in ("H1", "H2"):
        res[h]["p_holm"] = adj.get(h)
        res[h]["supported"] = bool(adj.get(h) is not None and adj[h] <= ALPHA)

    # H3 was registered on the datasets explained exactly in the campaign ("exact"); datasets explained
    # exactly afterwards through the active-feature path ("exact-active") are reported beside it, and H5
    # (explainer noise) applies only where the context explanations themselves are approximate.
    exact = sorted({r["dataset_id"] for r in rows if r.get("shapley") == "exact"})
    exact_any = sorted({r["dataset_id"] for r in rows if str(r.get("shapley", "")).startswith("exact")})
    approx = sorted({r["dataset_id"] for r in rows
                     if r["condition"] == reference and str(r.get("shapley", "")).startswith("approximate")})

    cells = {k: _mean(rs, "share_model") for k, rs in _by([r for r in rows if r["condition"] == reference],
                                                          "dataset_id", "seed").items() if k[0] in exact}
    vals = {f"{d}/{s}": m for (d, s), (m, n) in cells.items() if n}
    res["H3"] = {"cells": vals, "n_cells": len(vals), "min": min(vals.values()) if vals else None,
                 "supported": bool(vals) and all(v > SHARE_MIN for v in vals.values())}
    extra = {k: _mean(rs, "share_model") for k, rs in _by([r for r in rows if r["condition"] == reference],
                                                          "dataset_id", "seed").items()
             if k[0] in exact_any and k[0] not in exact}
    res["H3"]["descriptive_exact_active"] = {f"{d}/{s}": m for (d, s), (m, n) in extra.items() if n}

    q = {}
    for d, rs in _by([r for r in rows if r["condition"] == reference], "dataset_id").items():
        both = [r for r in rs if np.isfinite(r.get("rho_bar_same_label", np.nan)) and np.isfinite(r.get("rho_bar", np.nan))]
        den = 1 - _mean(both, "rho_bar")[0]
        q[str(d[0])] = {"Q": (1 - _mean(both, "rho_bar_same_label")[0]) / den if den > 0 else float("nan"),
                        "rows": len(both), "flip_rate": _mean(rs, "flip_rate")[0]}
    res["H4"] = {"datasets": q, "supported": bool(q) and all(np.isfinite(v["Q"]) and v["Q"] >= Q_MIN for v in q.values())}

    e = {}
    for d in approx:
        expl = [r for r in rows if r["dataset_id"] == d and r["condition"] == explainer]
        ctx = [r for r in rows if r["dataset_id"] == d and r["condition"] == reference]
        den = 1 - _mean(ctx, "rho_bar")[0]
        E = (1 - _mean(expl, "rho_bar_explainer")[0]) / den if den > 0 else float("nan")
        e[str(d)] = {"E": E, "separable": bool(np.isfinite(E) and E <= E_MAX)}
    res["H5"] = {"datasets": e, "separable": [int(d) for d, v in e.items() if v["separable"]]}
    keep = [d for d in sorted({r["dataset_id"] for r in rows}) if d in exact_any or e.get(str(d), {}).get("separable")]
    res["robustness"] = {
        "H1_one_minus_rho": trend(rows, rising_size, "one_minus_rho"),
        "H2_one_minus_rho": trend(rows, rising_ratio, "one_minus_rho"),
        "H1_kendall_distance": trend(rows, rising_size, "kendall_distance"),
        "H2_kendall_distance": trend(rows, rising_ratio, "kendall_distance"),
        "H1_exact_only": trend(rows, rising_size, "instability", datasets=exact_any),
        "H2_exact_only": trend(rows, rising_ratio, "instability", datasets=exact_any),
        "H1_without_inseparable": trend(rows, rising_size, "instability", datasets=keep),
        "H2_without_inseparable": trend(rows, rising_ratio, "instability", datasets=keep)}

    W = {k: _mean(rs, "W")[0] for k, rs in _by(rows, "dataset_id", "seed", "condition").items()}
    boot = {}
    for (d, s, c) in sorted(W):
        if c == bootstrap:
            lo, mid, hi = W.get((d, s, reference), np.nan), W[(d, s, c)], W.get((d, s, size_conditions[-1]), np.nan)
            boot[f"{d}/{s}"] = {"W_reference": lo, "W_bootstrap": mid, "W_largest": hi,
                                "between": bool(np.isfinite([lo, mid, hi]).all() and lo <= mid <= hi)}
    res["H6"] = {"cells": boot, "between": f"{sum(v['between'] for v in boot.values())}/{len(boot)}"}

    res["L1"] = first_order_law(rows, size_conditions[0], reference, size_conditions[-1],
                                (fracs[0], fracs[size_conditions.index(reference)], fracs[-1]),
                                bootstrap if any(r["condition"] == bootstrap for r in rows) else None)
    return res
