"""
Margin certificate for SHAP pairwise orderings across contexts, evaluated on the RQ1 chunks.
Registered before any of these quantities was computed (2026-11-18). A1 and A4 evaluate the
plug-in estimator, not the population bound: binning by b_hat from five contexts rejects even on
Gaussian data where Cantelli holds (see the tests). The finite-sample certificate A3 is the test
of a guarantee. Amended rules approved by the supervisor on 2026-11-18, before any real-data run:
A1 is descriptive; A3 below is the decision rule; A4 checks the plug-in estimator.

Object. For a chunk (dataset, seed, condition), a query and a feature pair i < j, with contexts
m = 0..M-1 drawn i.i.d. by the same design (so exchangeable):
    g_m = |phi_i(m)| - |phi_j(m)|
Two contexts disagree on the pair when the signs of g are strictly opposite (a tie is no
disagreement), exactly as the RQ1 Kendall distance counts it.

Certificate (Cantelli). If E g = Delta != 0 and Var g = sigma^2, a new context reverses the sign
of Delta with probability at most b = sigma^2 / (sigma^2 + Delta^2).

Plug-in evaluation. Calibration contexts CAL, test contexts TEST (and the swapped split). On CAL:
Delta_hat = mean g, s^2 = sample variance (ddof 1), b_hat = s^2 / (s^2 + Delta_hat^2) (0 when
s^2 = 0). Cells with Delta_hat = 0 are excluded and counted. On TEST: f = share of contexts whose
g is strictly opposite to Delta_hat; ties are counted.

  A1  per dataset, pool every cell, 10 equal-count bins of b_hat; the excess of a bin is
      mean f - mean b_hat. A dataset passes when the largest excess is <= TOLERANCE; A1 holds
      when every dataset passes.
  A2  descriptive: per level eps, the share of cells with b_hat <= eps and their test reversal
      rate, on all pairs and on pairs within the top-3 features (by mean |phi| on CAL); next to
      the exchangeability rank bound, which certifies level 1/(n+1) only when all n CAL contexts
      share the sign of Delta_hat strictly.
  A4  per (chunk, query): K_hat = mean over pairs of 2 p (1 - p), p = min(b_hat, 1/2) (an excluded
      pair gets p = 1/2, the largest value, since its b is undefined); K = Kendall distance over the
      TEST contexts. A dataset passes when mean K <= mean K_hat.
  Robustness: the swapped split; A1 and A4 on the datasets with exact Shapley values only.

Finite-sample certificate (Saw, Yang and Mo 1984, inequality (2.5), p. 131; needs only that the
n + 1 contexts are exchangeable). With n calibration contexts, lambda_hat = |Delta_hat| / s:
    b_fin = nu / (n + 1),  nu = ceil(V) - 1,  V = (n+1)(n^2 - 1 + n lambda_hat^2) / (n^2 lambda_hat^2).
nu is not computed by a floating ceiling: a cell is certified at level m / (n + 1) when
Delta_hat^2 > lambda_m^2 s^2 with lambda_m^2 = (n+1)(n^2-1) / (n (n m - 1)) (n = 5: 144 / (5 (5m-1))),
strictly and with a relative margin, so a floating equality never certifies (conservative by one
level at exact equality). s = 0 with Delta_hat != 0 gives 1/(n+1); Delta_hat = 0 gives 1.
Because the thresholds lambda_m are fixed, the guarantee is the joint one:
    P(certified at level m and the next context reverses) <= m / (n + 1),
not a conditional one (on +-1 coin data no distribution-free rule gets below 1/2 conditionally).

  A3  per dataset and level eps = m/(n+1), m in FIN_LEVELS: J = mean over ALL cells (excluded
      cells contribute 0) of 1{b_fin <= eps} * f. Theory gives E J <= eps. A dataset passes at a
      level when J - eps <= TOLERANCE; A3 holds when every dataset passes at every level.
      Also reported, descriptive only: J_iid = mean of 1{all n CAL signs agree strictly} * f,
      next to beta_n.
  A2 (finite) the same levels as A2, with b_fin; and the i.i.d. bound for cells whose n
      calibration contexts all share the sign strictly: beta_n = max_t t(1-t)^n + t^n(1-t).
  Check: b_fin >= (k + 1)/(n + 1), k = calibration contexts with g * Delta_hat <= 0. A cell
      that breaks it stops the tool.

    python -m scripts.margin_certificate
    python -m scripts.margin_certificate --root results/rq1_M10_nq30

Writes results-invariant/margin_certificate/<tree>_<root name>/: summary.json, a1_bins.csv,
a2_levels.csv, a4_by_dataset.csv. Exits non-zero when a chunk is missing or broken, or a dataset
has no usable cell.
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

from src import metrics as MT
from src.rq1_analysis import ChunkError, _context_explanations, _where, read_chunk
from tools.run_manifest import code_hash, git_state

CAL = (0, 1, 2, 3, 4)
TEST = (5, 6, 7, 8, 9)
TOLERANCE = 0.02
N_BINS = 10
EPS = (0.05, 0.1, 0.2)
FIN_LEVELS = (1, 2, 3)          # eps = m / (n + 1): 1/6, 1/3, 1/2 for n = 5
REL_MARGIN = 1e-12
TOP = 3
DEFAULT_ROOT = "results/rq1_M10_nq30"
OUT_DIR = "results-invariant/margin_certificate"


def pair_index(d: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(d, k=1)


def lambda2(m: int, n: int) -> float:
    return (n + 1) * (n * n - 1) / (n * (n * m - 1))


def finite_level(delta: np.ndarray, s2: np.ndarray, n: int) -> np.ndarray:
    """nu of the finite-sample bound b_fin = nu / (n + 1), in 1..n+1; n+1 where Delta_hat = 0."""
    delta, s2 = np.asarray(delta, float), np.asarray(s2, float)
    nu = np.full(delta.shape, n + 1, dtype=int)
    for m in range(n, 0, -1):                                  # smallest m wins
        ok = (delta ** 2 > lambda2(m, n) * s2 * (1 + REL_MARGIN)) & (delta != 0)
        nu = np.where(ok, m, nu)
    return nu


def beta_iid(n: int) -> float:
    """max over t of P(n i.i.d. signs agree and the next one is opposite)."""
    t = np.linspace(0.0, 1.0, 200001)
    return float(np.max(t * (1 - t) ** n + t ** n * (1 - t)))


def cells(phi: np.ndarray, cal, test) -> dict:
    """Per (query, pair) quantities of one chunk. phi has shape (M, queries, d)."""
    a = np.abs(np.asarray(phi, dtype=float))
    ii, jj = pair_index(a.shape[2])
    g = a[:, :, ii] - a[:, :, jj]                               # (M, Q, P)
    gc, gt = g[list(cal)], g[list(test)]
    delta = gc.mean(axis=0)
    s2 = gc.var(axis=0, ddof=1)
    excluded = delta == 0
    with np.errstate(divide="ignore", invalid="ignore"):
        b = np.where(s2 == 0, 0.0, s2 / (s2 + delta ** 2))
    sgn = np.sign(delta)
    reversed_ = (np.sign(gt) == -sgn[None]) & ~excluded[None]
    f = reversed_.mean(axis=0)
    test_ties = (gt == 0).sum(axis=0)
    all_same = (np.sign(gc) == sgn[None]).all(axis=0) & ~excluded
    mean_abs = a[list(cal)].mean(axis=0)                        # (Q, d)
    top = np.argsort(-mean_abs, axis=1, kind="stable")[:, :TOP]
    in_top = np.array([[(i in t) and (j in t) for i, j in zip(ii, jj)] for t in top])
    nu = finite_level(delta, s2, len(cal))
    k_rank = ((gc * delta[None]) <= 0).sum(axis=0)
    return {"b": b, "f": f, "excluded": excluded, "test_ties": test_ties, "all_same": all_same,
            "in_top": in_top, "nu": nu, "k_rank": k_rank}


def kendall_pair(phi: np.ndarray, c: dict, test) -> tuple[np.ndarray, np.ndarray]:
    """Per query: K_hat from the calibration bounds, K over the test contexts."""
    p = np.where(c["excluded"], 0.5, np.minimum(c["b"], 0.5))
    k_hat = (2 * p * (1 - p)).mean(axis=1)
    k = np.array([MT.kendall_distance(phi[list(test), q, :]) for q in range(phi.shape[1])])
    return k_hat, k


def discover(root: str) -> list[tuple[int, int, str]]:
    found = []
    for p in glob.glob(os.path.join(root, "*", "seed*", "*.done.json")):
        parts = Path(p).parts
        found.append((int(parts[-3]), int(parts[-2].removeprefix("seed")), parts[-1].removesuffix(".done.json")))
    return sorted(found)


def collect(root: str, cal, test) -> tuple[dict, dict]:
    """{dataset: {arrays pooled over its chunks}}, and counts per dataset."""
    pooled, counts = {}, {}
    for did, seed, cond in discover(root):
        meta, records = read_chunk(root, did, seed, cond)
        if meta["kind"] == "explainer":
            continue
        phi, _ = _context_explanations(meta, records, _where(meta))
        if phi.shape[0] <= max(max(cal), max(test)):
            raise ChunkError(f"{_where(meta)}: {phi.shape[0]} contexts, the split needs {max(max(cal), max(test)) + 1}")
        c = cells(phi, cal, test)
        k_hat, k = kendall_pair(phi, c, test)
        keep = ~c["excluded"]
        bad = keep & (c["nu"] < c["k_rank"] + 1)
        if bad.any():
            raise ChunkError(f"{_where(meta)}: {int(bad.sum())} cells with b_fin < (k + 1)/(n + 1)")
        P = pooled.setdefault(did, {"b": [], "f": [], "all_same": [], "in_top": [], "nu": [], "k_hat": [], "k": [],
                                    "nu_all": [], "f_all": [], "shapley": meta["shapley"]})
        for key in ("b", "f", "all_same", "in_top", "nu"):
            P[key].append(c[key][keep])
        P["nu_all"].append(c["nu"].ravel()); P["f_all"].append(c["f"].ravel())
        P.setdefault("all_same_all", []).append(c["all_same"].ravel())
        P["k_hat"].append(k_hat); P["k"].append(k)
        n = counts.setdefault(did, {"chunks": 0, "cells": 0, "excluded": 0, "test_ties": 0, "queries": 0})
        n["chunks"] += 1; n["cells"] += int(keep.sum()); n["excluded"] += int(c["excluded"].sum())
        n["test_ties"] += int(c["test_ties"][keep].sum()); n["queries"] += len(k)
    for P in pooled.values():
        for key in ("b", "f", "all_same", "in_top", "nu", "k_hat", "k", "nu_all", "f_all", "all_same_all"):
            P[key] = np.concatenate(P[key])
    return pooled, counts


def a1_bins(b: np.ndarray, f: np.ndarray) -> list[dict]:
    order = np.argsort(b, kind="stable")
    out = []
    for k, idx in enumerate(np.array_split(order, N_BINS)):
        if idx.size == 0:
            continue
        out.append({"bin": k, "cells": int(idx.size), "b_mean": float(b[idx].mean()),
                    "f_mean": float(f[idx].mean()), "excess": float(f[idx].mean() - b[idx].mean())})
    return out


def a2_levels(P: dict, n_cal: int) -> list[dict]:
    rows = []
    for scope, mask in (("all", np.ones_like(P["b"], dtype=bool)), ("top3", P["in_top"])):
        tot = int(mask.sum())
        for eps in EPS:
            cert = mask & (P["b"] <= eps)
            rows.append({"scope": scope, "method": "margin", "level": eps, "cells": tot,
                         "certified": int(cert.sum()), "certified_share": cert.sum() / tot if tot else float("nan"),
                         "test_reversal": float(P["f"][cert].mean()) if cert.any() else float("nan")})
        for m in FIN_LEVELS:
            cert = mask & (P["nu"] <= m)
            rows.append({"scope": scope, "method": "finite", "level": m / (n_cal + 1), "cells": tot,
                         "certified": int(cert.sum()), "certified_share": cert.sum() / tot if tot else float("nan"),
                         "test_reversal": float(P["f"][cert].mean()) if cert.any() else float("nan")})
        cert = mask & P["all_same"]
        rows.append({"scope": scope, "method": "iid_all_same", "level": beta_iid(n_cal), "cells": tot,
                     "certified": int(cert.sum()), "certified_share": cert.sum() / tot if tot else float("nan"),
                     "test_reversal": float(P["f"][cert].mean()) if cert.any() else float("nan")})
        rows.append({"scope": scope, "method": "rank", "level": 1 / (n_cal + 1), "cells": tot,
                     "certified": int(cert.sum()), "certified_share": cert.sum() / tot if tot else float("nan"),
                     "test_reversal": float(P["f"][cert].mean()) if cert.any() else float("nan")})
    return rows


def a3_joint(P: dict, n_cal: int) -> dict:
    out = {}
    for m in FIN_LEVELS:
        eps = m / (n_cal + 1)
        cert = P["nu_all"] <= m
        j = float(np.mean(cert * P["f_all"]))
        out[f"{m}/{n_cal + 1}"] = {"eps": eps, "J": j, "J_minus_eps": j - eps, "passes": bool(j - eps <= TOLERANCE),
                                   "cells": int(cert.size), "certified": int(cert.sum()),
                                   "certified_share": float(cert.mean())}
    return out


def evaluate(pooled: dict, n_cal: int, datasets=None) -> dict:
    ds = sorted(pooled) if datasets is None else [d for d in sorted(pooled) if d in datasets]
    a1, a3, a4, bins, levels = {}, {}, {}, [], []
    for did in ds:
        P = pooled[did]
        if P["b"].size == 0:
            raise ChunkError(f"dataset {did}: no usable cell")
        bb = a1_bins(P["b"], P["f"])
        worst = max(x["excess"] for x in bb)
        a1[did] = {"max_excess": worst, "passes": worst <= TOLERANCE, "cells": int(P["b"].size)}
        bins += [{"dataset_id": did, **x} for x in bb]
        a4[did] = {"K_mean": float(np.nanmean(P["k"])), "K_hat_mean": float(np.mean(P["k_hat"])),
                   "passes": bool(np.nanmean(P["k"]) <= np.mean(P["k_hat"])),
                   "queries_K_le_K_hat": f"{int(np.sum(P['k'] <= P['k_hat']))}/{int(np.sum(np.isfinite(P['k'])))}"}
        levels += [{"dataset_id": did, **x} for x in a2_levels(P, n_cal)]
        a3[did] = {"levels": a3_joint(P, n_cal)}
        a3[did]["passes"] = all(v["passes"] for v in a3[did]["levels"].values())
        if "all_same_all" in P:
            a3[did]["iid"] = {"beta": beta_iid(n_cal), "J_iid": float(np.mean(P["all_same_all"] * P["f_all"]))}
    return {"A1": {"datasets": a1, "holds": all(v["passes"] for v in a1.values()),
                   "passed": f"{sum(v['passes'] for v in a1.values())}/{len(a1)}"},
            "A3": {"datasets": a3, "tolerance": TOLERANCE, "holds": all(v["passes"] for v in a3.values()),
                   "passed": f"{sum(v['passes'] for v in a3.values())}/{len(a3)}"},
            "A4": {"datasets": a4, "passed": f"{sum(v['passes'] for v in a4.values())}/{len(a4)}"},
            "_bins": bins, "_levels": levels}


def _write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args(argv)
    if not os.path.isdir(args.root):
        print(f"STOP: {args.root} does not exist"); return 2
    out = os.path.join(args.out, Path(args.root).parent.name + "_" + Path(args.root).name)
    os.makedirs(out, exist_ok=True)
    try:
        main_pool, counts = collect(args.root, CAL, TEST)
        swap_pool, _ = collect(args.root, TEST, CAL)
        main_res = evaluate(main_pool, len(CAL))
        swap_res = evaluate(swap_pool, len(TEST))
        exact = {d for d, P in main_pool.items() if P["shapley"] == "exact"}
        exact_res = evaluate(main_pool, len(CAL), exact)
    except ChunkError as e:
        print(f"STOP: {e}"); return 1
    summary = {"root": args.root, "split": {"calibration": CAL, "test": TEST}, "tolerance": TOLERANCE,
               "bins": N_BINS, "eps": EPS, "counts": counts,
               "beta_iid": beta_iid(len(CAL)),
               "A1": main_res["A1"], "A3": main_res["A3"], "A4": main_res["A4"],
               "robustness": {"swapped": {"A1": swap_res["A1"], "A3": swap_res["A3"], "A4": swap_res["A4"]},
                              "exact_only": {"datasets": sorted(exact), "A1": exact_res["A1"],
                                             "A3": exact_res["A3"], "A4": exact_res["A4"]}},
               "analysis": {**code_hash(), "commit": git_state()["commit"]}}
    with open(os.path.join(out, "summary.json"), "w", newline="\n", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    _write_csv(os.path.join(out, "a1_bins.csv"), main_res["_bins"])
    _write_csv(os.path.join(out, "a2_levels.csv"), main_res["_levels"])
    _write_csv(os.path.join(out, "a4_by_dataset.csv"),
               [{"dataset_id": d, **v} for d, v in main_res["A4"]["datasets"].items()])
    print(f"A3 holds: {main_res['A3']['holds']} ({main_res['A3']['passed']} datasets); "
          f"swapped A3 {swap_res['A3']['passed']}; exact-only A3 {exact_res['A3']['passed']}; "
          f"A1 (descriptive) within tolerance: {main_res['A1']['passed']}; "
          f"A4 passed {main_res['A4']['passed']}; swapped A1 {swap_res['A1']['passed']}, "
          f"A4 {swap_res['A4']['passed']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
