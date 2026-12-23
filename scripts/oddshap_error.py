"""
The campaign's approximate Shapley values (OddSHAP, 2,048 coalitions) against the exact values of the
same model, contexts and queries, on the three datasets the campaign explained approximately; and the
checks that the two roots drew the same contexts.

The two do not explain the same output. shapiq 1.7.0 calls predict_logits when the model has it, and
TabPFNClassifier does, so the campaign's approximate values explain the logit of the positive class;
the exact path explains its probability, the output explained on the other datasets. The difference
measured here is therefore the change of output plus the approximation error, not the error of OddSHAP
alone: the L2 difference mostly reflects the scale. An explanation whose values sum to more than 1 in
absolute value cannot explain a difference of two probabilities; these are counted.

Check of the exact root against the campaign root (every chunk):
  - the same context rows (index_sha256) and queries;
  - predicted probabilities within the published tolerance of results/batch_invariance.json;
  - phi exactly 0 where the query value equals the baseline value, taken from the table and the
    baseline in use (not inferred from phi), and k = the number of the other features;
  - efficiency: prob - sum(phi) is v(empty) = f_C(baseline), so it must be the same for all queries of
    a context; the same for the two cross terms, whose model and baseline are swapped;
  - the two parts of the decomposition add up to the change of the explanation.

Differences, per dataset, pooled over the seeds, designs, contexts and queries:
  - relative L2 difference of phi per explanation (median, maximum), and the part left after the best
    single scale factor per explanation;
  - pairs reversed: a pair (i, j) counts when the exact |phi_i| and |phi_j| differ, and is reversed when
    OddSHAP orders it strictly the other way. Also on the pairs certified at beta_{5,0} by the exact
    values, on all ten contexts;
  - ties: the pairs with equal exact values that OddSHAP orders anyway;
  - the same after setting phi = 0 for the features equal to the baseline, and only for them.

    python -m scripts.oddshap_error

Writes results-invariant/oddshap_error/summary.json; exits 1 when a check fails.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

import config as C
from scripts.margin_certificate import CAL, TEST, cells, pair_index
from scripts.phi0_variant import DATASETS, zero_mask
from src.rq1 import decompose
from src.rq1_analysis import _context_explanations, _where, read_chunk

APPROX = "results/rq1_M10_nq30"
EXACT = "results/rq1_M10_nq30_exact"
OUT = "results-invariant/oddshap_error"
CONDITIONS = ("size-0.25", "size-0.50", "size-0.80", "ratio-0.50x", "ratio-0.25x")


def pair_errors(approx: np.ndarray, exact: np.ndarray, certified: np.ndarray) -> dict:
    """Counts over the cells (context, query, pair). approx, exact: (M, Q, d); certified: (Q, pairs)."""
    ii, jj = pair_index(exact.shape[2])
    ge = np.sign(np.abs(exact[:, :, ii]) - np.abs(exact[:, :, jj]))
    ga = np.sign(np.abs(approx[:, :, ii]) - np.abs(approx[:, :, jj]))
    differ, rev = ge != 0, ga * ge < 0
    cert = np.broadcast_to(certified[None], ge.shape)
    return {"pairs": int(ge.size), "pairs_differ": int(differ.sum()), "reversed": int(rev.sum()),
            "certified_differ": int((differ & cert).sum()), "certified_reversed": int((rev & cert).sum()),
            "exact_ties": int((~differ).sum()), "exact_ties_ordered": int((~differ & (ga != 0)).sum())}


def relative_l2(approx: np.ndarray, exact: np.ndarray) -> np.ndarray:
    return (np.linalg.norm(approx - exact, axis=-1) / np.linalg.norm(exact, axis=-1)).ravel()


def shape_residual(approx: np.ndarray, exact: np.ndarray) -> np.ndarray:
    """|approx - s exact| / |approx| with the least-squares scale s of each explanation."""
    s = (approx * exact).sum(-1) / (exact * exact).sum(-1)
    return (np.linalg.norm(approx - s[..., None] * exact, axis=-1) / np.linalg.norm(approx, axis=-1)).ravel()


def contexts(records) -> list[dict]:
    return sorted((r for r in records if r["record"] == "context"), key=lambda r: r["m"])


def check_chunk(meta_a, rec_a, meta_e, rec_e, Q: np.ndarray, tol: float) -> dict:
    """The comparability checks of one chunk; every entry is a count of violations or a maximum."""
    ca, ce = contexts(rec_a), contexts(rec_e)
    _, pa = _context_explanations(meta_a, rec_a, _where(meta_a))
    phi, pe = _context_explanations(meta_e, rec_e, _where(meta_e))
    mask = np.array([zero_mask(c["baseline"], Q) for c in ce])                  # (M, Q, d)
    k = np.full(mask.shape[:2], -1)
    for r in rec_e:
        if r["record"] == "explanation":
            k[r["m"], r["query"]] = r["k"]
    v0 = pe - phi.sum(axis=2)
    out = {"contexts": len(ce), "contexts_equal": sum(a["index_sha256"] == e["index_sha256"] for a, e in zip(ca, ce)),
           "queries_equal": meta_a["query_test_index"] == meta_e["query_test_index"],
           "probabilities": int(pe.size), "prob_max_abs_diff": float(np.abs(pa - pe).max()),
           "prob_over_tolerance": int((np.abs(pa - pe) > tol).sum()),
           "labels_changed": int(((pa >= 0.5) != (pe >= 0.5)).sum()),
           "null_cells": int(mask.sum()), "cells": int(mask.size), "null_cells_not_zero": int((phi[mask] != 0).sum()),
           "zero_cells_not_null": int((phi[~mask] == 0).sum()),
           "k_wrong": int((k != (~mask).sum(axis=2)).sum()), "k_max": int(k.max()),
           "efficiency_max_spread": float(np.ptp(v0, axis=1).max())}
    cross = [r for r in rec_e if r["record"] == "cross"]
    if cross:
        M, nq, d = phi.shape
        m0, zm = np.zeros((M, nq, d)), np.zeros((M, nq, d))
        for r in cross:
            m0[r["m"], r["query"]] = r["phi_m_base0"]; zm[r["m"], r["query"]] = r["phi_0_basem"]
        gap = 0.0
        for m in range(1, M):
            model, base = decompose(phi[0], phi[m], m0[m], zm[m])
            gap = max(gap, float(np.abs(model + base - (phi[m] - phi[0])).max()))
        spread = max(float(np.ptp(pe[1:] - m0[1:].sum(axis=2), axis=1).max()),           # f_m under baseline 0
                     float(np.ptp(pe[0][None] - zm[1:].sum(axis=2), axis=1).max()))      # f_0 under baseline m
        out |= {"cross_terms": len(cross), "decomposition_max_gap": gap, "cross_efficiency_max_spread": spread,
                "cross_null_not_zero": int((m0[1:][np.broadcast_to(mask[0], m0[1:].shape)] != 0).sum()
                                           + (zm[1:][mask[1:]] != 0).sum())}
    return out


def verdict(ch: dict, tol: float) -> bool:
    return bool(ch["contexts"] == ch["contexts_equal"] and ch["queries_equal"] and ch["prob_over_tolerance"] == 0
                and ch["null_cells_not_zero"] == 0 and ch["k_wrong"] == 0 and ch["efficiency_max_spread"] <= tol
                and ch.get("decomposition_max_gap", 0.0) <= 1e-12 and ch.get("cross_null_not_zero", 0) == 0
                and ch.get("cross_efficiency_max_spread", 0.0) <= tol)


def summarise(parts: list[dict], l2: list[np.ndarray], shape: list[np.ndarray]) -> dict:
    s = {k: sum(p[k] for p in parts) for k in parts[0]}
    v, w = np.concatenate(l2), np.concatenate(shape)
    pct = lambda a, b: 100 * s[a] / s[b] if s[b] else None
    return {**s, "reversed_pct": pct("reversed", "pairs_differ"),
            "certified_reversed_pct": pct("certified_reversed", "certified_differ"),
            "exact_ties_ordered_pct": pct("exact_ties_ordered", "exact_ties"),
            "explanations": int(v.size), "rel_l2_median": float(np.median(v)), "rel_l2_max": float(v.max()),
            "shape_residual_median": float(np.median(w)), "shape_residual_max": float(w.max())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--approx", default=APPROX)
    ap.add_argument("--exact", default=EXACT)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    from scripts.run_rq1 import LOCK, make_loader
    from tools.run_manifest import code_hash, git_state
    tol = json.load(open("results/batch_invariance.json"))["tolerance"]
    load = make_loader({d["id"]: d for d in json.load(open(LOCK))["datasets"]})
    checks, res = {}, {}
    for did in DATASETS:
        acc = {}
        for seed in C.RQ1_SEEDS:
            X_test = load(did, seed)[3]
            for cond in CONDITIONS:
                ma, ra = read_chunk(args.approx, did, seed, cond)
                me, re_ = read_chunk(args.exact, did, seed, cond)
                Q = X_test[np.asarray(me["query_test_index"])]
                ch = check_chunk(ma, ra, me, re_, Q, tol)
                checks[f"{did}/seed{seed}/{cond}"] = {**ch, "passes": verdict(ch, tol)}
                approx, _ = _context_explanations(ma, ra, _where(ma))
                exact, _ = _context_explanations(me, re_, _where(me))
                mask = np.array([zero_mask(c["baseline"], Q) for c in contexts(re_)])
                c = cells(exact, CAL, TEST)
                certified = (c["k_rank"] == 0) & ~c["excluded"]
                for tag, a in (("oddshap", approx), ("oddshap_phi0", np.where(mask, 0.0, approx))):
                    for scope in ("all_designs", cond):
                        P, L, S = acc.setdefault((tag, scope), ([], [], []))
                        pr = pair_errors(a, exact, certified)
                        pr["sum_over_one"] = int((np.abs(a.sum(axis=2)) > 1).sum())
                        P.append(pr); L.append(relative_l2(a, exact)); S.append(shape_residual(a, exact))
        res[str(did)] = {tag: {scope: summarise(*acc[(tag, scope)]) for (t, scope) in acc if t == tag}
                         for tag in ("oddshap", "oddshap_phi0")}
    failed = [k for k, v in checks.items() if not v["passes"]]
    out = {"approx_root": args.approx, "exact_root": args.exact, "tolerance": tol, "chunks": len(checks),
           "chunks_failed": failed, "checks": checks, "datasets": res,
           "analysis": {**code_hash(), "commit": git_state()["commit"]}}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", newline="\n") as f:
        json.dump(out, f, indent=1)
    tot = lambda k: sum(v.get(k, 0) for v in checks.values())
    mx = lambda k: max(v.get(k, 0.0) for v in checks.values())
    print(f"{len(checks)} chunks, {len(failed)} failed {failed}; contexts equal {tot('contexts_equal')}/{tot('contexts')}; "
          f"probabilities {tot('probabilities')}, max diff {mx('prob_max_abs_diff'):.2e}, labels changed {tot('labels_changed')}; "
          f"null cells {tot('null_cells')}/{tot('cells')}, nonzero {tot('null_cells_not_zero')}; zero but active "
          f"{tot('zero_cells_not_null')}; k max {mx('k_max')}; efficiency spread {mx('efficiency_max_spread'):.2e}, cross "
          f"{mx('cross_efficiency_max_spread'):.2e}; decomposition gap {mx('decomposition_max_gap'):.2e} over {tot('cross_terms')} terms")
    for did, r in res.items():
        for tag, v in r.items():
            for scope in ("all_designs", "size-0.50"):
                a = v[scope]
                print(f"{did} {tag:13s} {scope:12s} L2 median {a['rel_l2_median']:.2e} max {a['rel_l2_max']:.2e} "
                      f"shape {a['shape_residual_median']:.3f} max {a['shape_residual_max']:.3f} | sum>1 {a['sum_over_one']} | reversed "
                      f"{a['reversed_pct']:.3f}% of {a['pairs_differ']} | certified {a['certified_reversed_pct']:.4f}% of "
                      f"{a['certified_differ']} | exact ties ordered {a['exact_ties_ordered']}/{a['exact_ties']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
