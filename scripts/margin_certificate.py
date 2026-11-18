"""
Margin certificate for SHAP pairwise orderings across contexts, evaluated on the RQ1 chunks.
Registered before any of these quantities was computed (2026-11-18); the decision rules below
are the registered ones and must not change.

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
TOP = 3
DEFAULT_ROOT = "results/rq1_M10_nq30"
OUT_DIR = "results-invariant/margin_certificate"


def pair_index(d: int) -> tuple[np.ndarray, np.ndarray]:
    return np.triu_indices(d, k=1)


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
    return {"b": b, "f": f, "excluded": excluded, "test_ties": test_ties, "all_same": all_same,
            "in_top": in_top}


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
        P = pooled.setdefault(did, {"b": [], "f": [], "all_same": [], "in_top": [], "k_hat": [], "k": [],
                                    "shapley": meta["shapley"]})
        for key in ("b", "f", "all_same", "in_top"):
            P[key].append(c[key][keep])
        P["k_hat"].append(k_hat); P["k"].append(k)
        n = counts.setdefault(did, {"chunks": 0, "cells": 0, "excluded": 0, "test_ties": 0, "queries": 0})
        n["chunks"] += 1; n["cells"] += int(keep.sum()); n["excluded"] += int(c["excluded"].sum())
        n["test_ties"] += int(c["test_ties"][keep].sum()); n["queries"] += len(k)
    for P in pooled.values():
        for key in ("b", "f", "all_same", "in_top", "k_hat", "k"):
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
        cert = mask & P["all_same"]
        rows.append({"scope": scope, "method": "rank", "level": 1 / (n_cal + 1), "cells": tot,
                     "certified": int(cert.sum()), "certified_share": cert.sum() / tot if tot else float("nan"),
                     "test_reversal": float(P["f"][cert].mean()) if cert.any() else float("nan")})
    return rows


def evaluate(pooled: dict, n_cal: int, datasets=None) -> dict:
    ds = sorted(pooled) if datasets is None else [d for d in sorted(pooled) if d in datasets]
    a1, a4, bins, levels = {}, {}, [], []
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
    return {"A1": {"datasets": a1, "holds": all(v["passes"] for v in a1.values()),
                   "passed": f"{sum(v['passes'] for v in a1.values())}/{len(a1)}"},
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
               "A1": main_res["A1"], "A4": main_res["A4"],
               "robustness": {"swapped": {"A1": swap_res["A1"], "A4": swap_res["A4"]},
                              "exact_only": {"datasets": sorted(exact), "A1": exact_res["A1"], "A4": exact_res["A4"]}},
               "analysis": {**code_hash(), "commit": git_state()["commit"]}}
    with open(os.path.join(out, "summary.json"), "w", newline="\n", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    _write_csv(os.path.join(out, "a1_bins.csv"), main_res["_bins"])
    _write_csv(os.path.join(out, "a2_levels.csv"), main_res["_levels"])
    _write_csv(os.path.join(out, "a4_by_dataset.csv"),
               [{"dataset_id": d, **v} for d, v in main_res["A4"]["datasets"].items()])
    print(f"A1 holds: {main_res['A1']['holds']} ({main_res['A1']['passed']} datasets); "
          f"A4 passed {main_res['A4']['passed']}; swapped A1 {swap_res['A1']['passed']}, "
          f"A4 {swap_res['A4']['passed']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
