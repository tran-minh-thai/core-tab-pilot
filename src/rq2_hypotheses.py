"""
The registered hypotheses of RQ2 (design approved 2026-10-01), evaluated on the per-query and
transfer rows of src/rq2_analysis.py. The unit of inference is the dataset: each measure is
averaged over every seed and query of a dataset, on the queries every method explained.

  H2.1  fid_e differs between V1, V2 and LIME at the reference context: Friedman over datasets;
        Nemenyi critical difference of the mean ranks; Wilcoxon for the three pairs, Holm
  H2.2  V2's rules are shorter than V1's: one-sided Wilcoxon over datasets
  H2.3  fid_e differs between the context sizes, per method: Friedman over datasets, with how many
        datasets rise and fall from the smallest to the largest context
  The main family {H2.1 overall, H2.2, H2.3 for V2} is corrected by Holm at ALPHA.
  T4    distributions of delta, of the tightness 2a - 1 and of the margin bound's slack, per
        method and context pair (no test: these are identities and an inequality)
  case  credit-g, first seed, reference context, V2: the query at the lower median of fid_e
        (rows sorted by fid_e, then by query index)
"""
from __future__ import annotations
import itertools

import numpy as np
from scipy.stats import friedmanchisquare, studentized_range, wilcoxon

from src.rq1_hypotheses import holm

ALPHA = 0.05
METHODS = ("V1", "V2", "LIME")
BOOTSTRAP = 10000
CASE = {"dataset_id": 31, "method": "V2"}


def _mean(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    return float(v.mean()) if v.size else float("nan")


def common_queries(rows, context: str) -> set:
    """(dataset, seed, query) explained by every method under the context."""
    by = {}
    for r in rows:
        if r["context"] == context and r["explained"]:
            by.setdefault((r["dataset_id"], r["seed"], r["query"]), set()).add(r["method"])
    return {k for k, m in by.items() if set(METHODS) <= m}


def dataset_means(rows, context: str, key: str, methods=METHODS, keep=None) -> dict:
    """{dataset: {method: mean of key}} over the kept (dataset, seed, query)."""
    out = {}
    for r in rows:
        if r["context"] != context or r["method"] not in methods or key not in r:
            continue
        if keep is not None and (r["dataset_id"], r["seed"], r["query"]) not in keep:
            continue
        out.setdefault(r["dataset_id"], {}).setdefault(r["method"], []).append(r[key])
    return {d: {m: _mean(v) for m, v in ms.items()} for d, ms in out.items()}


def _paired(means, a, b):
    ds = sorted(d for d in means if np.isfinite(means[d].get(a, np.nan)) and np.isfinite(means[d].get(b, np.nan)))
    return ds, np.array([means[d][a] for d in ds]), np.array([means[d][b] for d in ds])


def _wilcoxon(x, y, alternative="two-sided"):
    diff = x - y
    if diff.size == 0 or np.all(diff == 0):
        return {"n": int(diff.size), "p": 1.0 if diff.size else None, "note": "no non-zero difference"}
    res = wilcoxon(x, y, alternative=alternative)
    return {"n": int(diff.size), "statistic": float(res.statistic), "p": float(res.pvalue)}


def bootstrap_ci(values, seed: int = 0, n: int = BOOTSTRAP) -> list:
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def friedman(table: np.ndarray, labels) -> dict:
    """table: datasets x treatments. Friedman's test, mean ranks, Nemenyi critical difference."""
    from scipy.stats import rankdata
    n, k = table.shape
    out = {"n_datasets": int(n), "treatments": list(labels)}
    if n < 2:
        return {**out, "p": None, "note": "fewer than two datasets"}
    ranks = np.vstack([rankdata(-row) for row in table])               # rank 1 = highest
    cd = studentized_range.ppf(1 - ALPHA, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    try:
        res = friedmanchisquare(*table.T)
        p, stat = float(res.pvalue), float(res.statistic)
    except ValueError as e:                                             # e.g. every row identical
        p, stat = 1.0, float("nan"); out["note"] = str(e)
    return {**out, "statistic": stat, "p": p, "mean_ranks": dict(zip(labels, ranks.mean(axis=0).tolist())),
            "nemenyi_cd": float(cd)}


def evaluate(rows: list[dict], transfer: list[dict], sizes: list[str], reference: str) -> dict:
    """sizes: the size contexts from the smallest to the largest; reference: the first reference context."""
    res = {"alpha": ALPHA}
    keep = common_queries(rows, reference)
    res["common_queries"] = len(keep)
    fid = dataset_means(rows, reference, "fid_e", keep=keep)
    ds = sorted(d for d in fid if all(np.isfinite(fid[d].get(m, np.nan)) for m in METHODS))
    table = np.array([[fid[d][m] for m in METHODS] for d in ds])
    h1 = friedman(table, METHODS) if len(ds) else {"p": None, "note": "no dataset with every method"}
    pairs = {}
    for a, b in itertools.combinations(METHODS, 2):
        dd, x, y = _paired(fid, a, b)
        pairs[f"{a}-{b}"] = {**_wilcoxon(x, y), "mean_difference": float(np.mean(x - y)) if dd else None,
                             "ci95": bootstrap_ci(x - y) if dd else None}
    adj = holm({k: v["p"] for k, v in pairs.items() if v.get("p") is not None})
    for k in pairs:
        pairs[k]["p_holm"] = adj.get(k)
    h1["pairs"] = pairs
    h1["means"] = {m: {"mean": float(table[:, i].mean()) if len(ds) else None,
                       "ci95": bootstrap_ci(table[:, i]) if len(ds) else None} for i, m in enumerate(METHODS)}
    res["H2.1"] = h1

    rl = dataset_means(rows, reference, "rule_length", methods=("V1", "V2"), keep=keep)
    dd, v2, v1 = _paired(rl, "V2", "V1")
    res["H2.2"] = {**_wilcoxon(v2, v1, alternative="less"), "datasets_shorter": f"{int((v2 < v1).sum())}/{len(dd)}",
                   "mean_difference": float(np.mean(v2 - v1)) if dd else None}

    res["H2.3"] = {}
    for m in METHODS:
        per = {c: dataset_means(rows, c, "fid_e", methods=(m,)) for c in sizes}
        ds3 = sorted(set.intersection(*[{d for d, v in per[c].items() if np.isfinite(v.get(m, np.nan))} for c in sizes]))
        t = np.array([[per[c][d][m] for c in sizes] for d in ds3]) if ds3 else np.zeros((0, len(sizes)))
        f = friedman(t, sizes) if ds3 else {"p": None, "note": "no dataset with every size"}
        f["datasets_rising"] = f"{int((t[:, -1] > t[:, 0]).sum())}/{len(ds3)}" if ds3 else None
        f["datasets_falling"] = f"{int((t[:, -1] < t[:, 0]).sum())}/{len(ds3)}" if ds3 else None
        res["H2.3"][m] = f

    family = {"H2.1": res["H2.1"].get("p"), "H2.2": res["H2.2"].get("p"), "H2.3-V2": res["H2.3"]["V2"].get("p")}
    adj = holm({k: v for k, v in family.items() if v is not None})
    res["main_family"] = {k: {"p": family[k], "p_holm": adj.get(k),
                              "supported": bool(adj.get(k) is not None and adj[k] <= ALPHA)} for k in family}

    t4 = {}
    for r in transfer:
        t4.setdefault((r["method"], r["to"]), []).append(r)
    q = lambda v: [float(x) for x in np.nanpercentile(v, [25, 50, 75])] if np.isfinite(v).any() else None
    res["T4"] = {f"{m} {reference}->{to}": {
        "n": len(v), "flipped": int(sum(r["delta"] > 0 for r in v)),
        "delta_q": q(np.array([r["delta"] for r in v])),
        "tightness_q": q(np.array([r["tightness"] for r in v], dtype=float)),
        "bound_attained": int(sum(r["delta"] > 0 and r["a"] in (0.0, 1.0) for r in v)),
        "margin_slack_q": q(np.array([r["margin_slack"] for r in v]))} for (m, to), v in sorted(t4.items())}

    case = sorted((r for r in rows if r["dataset_id"] == CASE["dataset_id"] and r["context"] == reference
                   and r["method"] == CASE["method"] and r["explained"]
                   and r["seed"] == min(x["seed"] for x in rows if x["dataset_id"] == CASE["dataset_id"])),
                  key=lambda r: (r["fid_e"], r["query"]))
    res["case"] = ({"dataset_id": CASE["dataset_id"], "seed": case[0]["seed"], "query": case[(len(case) - 1) // 2]["query"],
                    "fid_e": case[(len(case) - 1) // 2]["fid_e"], "rule": "lower median of fid_e, then query index",
                    "candidates": len(case)} if case else {"note": "the case dataset is not in these rows"})
    return res
