"""
A qualitative example on real data for the sign certificate: one query of one RQ1 chunk that has
both a pair certified at the strictest level beta_{n,0} whose order holds on every test context,
and an uncertified pair whose order changes between test contexts.

Selection rule, fixed before the example is read:
  certified pair    K = 0 (all n calibration signs agree with Delta_hat, so b_iid = beta_{n,0})
                    and f = 0 (the order holds on every test context); among these, the pair with
                    the largest mean |phi_i| + |phi_j| over the calibration contexts.
  uncertified pair  b_iid = 1 (K >= n/2, no certificate at any level) and 0 < f < 1, so both
                    orders occur among the test contexts; among these, the largest f, then the
                    largest mean |phi_i| + |phi_j| over the calibration contexts.
  query             the query whose uncertified pair ranks first under that order; ties go to the
                    lowest query index.
  two test contexts the first test context (in index order) where the uncertified pair keeps the
                    calibration order, and the first where it is reversed.
Fallback, when no query has both kinds: the query with the most frequently reversed pair, reported
with its best certified pair if it has one.

Reads the chunk through the RQ1 reader (checksum checked) and the certificate cells of
margin_certificate, so the numbers are the ones the certificate evaluation uses. Writes
results-invariant/qualitative_example/<dataset>_s<seed>_<condition>.json; no timings.

    python -m scripts.qualitative_example
    python -m scripts.qualitative_example --dataset 37 --seed 11 --condition size-0.50
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from scripts import margin_certificate as MC
from src.rq1_analysis import ChunkError, _context_explanations, read_chunk
from tools.run_manifest import code_hash, git_state

DEFAULT_ROOT = "results/rq1_M10_nq30"
OUT_DIR = "results-invariant/qualitative_example"


def ranks_by_abs(phi: np.ndarray) -> list[int]:
    """1-based rank of each feature by |phi|, largest first; ties keep the feature order."""
    order = np.argsort(-np.abs(phi), kind="stable")
    r = np.empty(len(phi), dtype=int)
    r[order] = np.arange(1, len(phi) + 1)
    return r.tolist()


def select(phi: np.ndarray, cal, test) -> dict:
    """Apply the selection rule to phi of shape (M, queries, d)."""
    c = MC.cells(phi, cal, test)
    ii, jj = MC.pair_index(phi.shape[2])
    n = len(cal)
    mass = np.abs(phi[list(cal)]).mean(axis=0)                  # (Q, d)
    weight = mass[:, ii] + mass[:, jj]                          # (Q, P)
    cert = (c["k_rank"] == 0) & (c["f"] == 0) & ~c["excluded"]
    unc = (c["b_iid"] == 1) & (c["f"] > 0) & (c["f"] < 1) & ~c["excluded"]
    best = None
    for q in range(phi.shape[1]):
        if not (cert[q].any() and unc[q].any()):
            continue
        p = max(np.flatnonzero(unc[q]), key=lambda p: (c["f"][q, p], weight[q, p]))
        key = (c["f"][q, p], weight[q, p])
        if best is None or key > best[0]:
            best = (key, q, p)
    fallback = best is None
    if fallback:
        q, p = np.unravel_index(np.argmax(np.where(c["excluded"], -1, c["f"])), c["f"].shape)
    else:
        _, q, p = best
    cp = max(np.flatnonzero(cert[q]), key=lambda x: weight[q, x]) if cert[q].any() else None
    return {"cells": c, "pairs": (ii, jj), "query": int(q), "uncertified": int(p),
            "certified": None if cp is None else int(cp), "fallback": fallback, "n": n,
            "eligible_queries": int(sum(cert[k].any() and unc[k].any() for k in range(phi.shape[1])))}


def pair_report(phi, sel, p, q, cal, test, names) -> dict:
    c = sel["cells"]; ii, jj = sel["pairs"]
    i, j = int(ii[p]), int(jj[p])
    g_cal = np.abs(phi[list(cal), q, i]) - np.abs(phi[list(cal), q, j])
    g_test = np.abs(phi[list(test), q, i]) - np.abs(phi[list(test), q, j])
    return {"features": [names[i], names[j]], "feature_index": [i, j],
            "Gamma_sign_calibration": np.sign(g_cal).astype(int).tolist(),
            "Gamma_calibration": g_cal.tolist(),
            "Delta_hat_sign": int(np.sign(g_cal.mean())),
            "K": int(c["k_rank"][q, p]), "B_iid": float(c["b_iid"][q, p]),
            "Gamma_sign_test": np.sign(g_test).astype(int).tolist(),
            "reversal_frequency_f": float(c["f"][q, p])}


def build(root: str, did: int, seed: int, cond: str, names: list[str]) -> dict:
    meta, records = read_chunk(root, did, seed, cond)
    where = f"{did}/seed{seed}/{cond}"
    phi, prob = _context_explanations(meta, records, where)
    if len(names) != phi.shape[2]:
        raise ChunkError(f"{where}: {len(names)} feature names for d = {phi.shape[2]}")
    cal, test = MC.CAL, MC.TEST
    sel = select(phi, cal, test)
    q = sel["query"]
    unc = pair_report(phi, sel, sel["uncertified"], q, cal, test, names)
    cert = None if sel["certified"] is None else pair_report(phi, sel, sel["certified"], q, cal, test, names)
    s = unc["Delta_hat_sign"]
    keep = [m for m, g in zip(test, unc["Gamma_sign_test"]) if g == s]
    flip = [m for m, g in zip(test, unc["Gamma_sign_test"]) if g == -s]
    shown = ([keep[0]] if keep else []) + ([flip[0]] if flip else [])
    contexts = [{"context": int(m), "role": "keeps calibration order" if m in keep else "reversed",
                 "prob": float(prob[m, q]), "phi": dict(zip(names, phi[m, q].tolist())),
                 "rank_by_abs_phi": dict(zip(names, ranks_by_abs(phi[m, q])))} for m in shown]
    return {"chunk": where, "shapley": meta.get("shapley"), "calibration_contexts": list(cal),
            "test_contexts": list(test), "beta_n0": MC.beta_nk(len(cal), 0),
            "selection": {"query": q, "fallback": sel["fallback"], "eligible_queries": sel["eligible_queries"],
                          "queries": int(phi.shape[1])},
            "certified_pair": cert, "uncertified_pair": unc, "test_contexts_shown": contexts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--dataset", type=int, default=37)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--condition", default="size-0.50")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args(argv)
    from src.data import load_table
    names = list(load_table(args.dataset).feature_names)
    try:
        res = build(args.root, args.dataset, args.seed, args.condition, names)
    except ChunkError as e:
        print(f"STOP: {e}"); return 1
    res["analysis"] = {**code_hash(), "commit": git_state()["commit"]}
    os.makedirs(args.out, exist_ok=True)
    path = Path(args.out) / f"{args.dataset}_s{args.seed}_{args.condition}.json"
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    u, c = res["uncertified_pair"], res["certified_pair"]
    print(f"query {res['selection']['query']} ({res['selection']['eligible_queries']}/{res['selection']['queries']} "
          f"eligible, fallback {res['selection']['fallback']}); certified {c and c['features']} K={c and c['K']}; "
          f"uncertified {u['features']} K={u['K']} f={u['reversal_frequency_f']} -> {path.as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
