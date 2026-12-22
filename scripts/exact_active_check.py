"""
Checks of the active-feature exact path before the exact campaign runs, and its cost.

    python -m scripts.exact_active_check --rows-only     # count the rows to score; no model (any machine)
    python -m scripts.exact_active_check                 # every check, written to the probe tree
    python -m scripts.exact_active_check --reportable    # every check, reportable (measurement GPU)

The rows to score depend only on the data: the contexts are drawn by the campaign's random streams,
the baseline is a function of the context, and a query needs 2^k rows where k is the number of its
features that differ from the baseline. So the row count of the whole plan is exact, and only the
rows per second come from a measurement.

Checks with TabPFN (the exit code is 1 if one fails):
  full_vs_active   ilpd (d = 10), seed 11, the first context of size 0.50, all 30 queries: the
                   active path against the full 2^10 enumeration of the campaign
  full_vs_active   credit-approval (d = 14), same context, the first 3 queries, against all 2^14
  duplicates       rows repeated inside one call get the same probability; the same rows in
                   another composition of the call agree within the published tolerance
  reproduction     for the three approximately explained datasets, seed 11, size 0.50, every
                   context: the drawn row indices equal the stored index_sha256, and f(x) from the
                   active path equals the stored probability within the published tolerance
  timing           seconds and rows of one credit-g context, and the projected campaign time
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

import config as C
from src import rq1 as R
from src.exact_shapley import baseline_values

TOL = 1e-5                                    # results/batch_invariance.json, "tolerance"
DATASETS = (29, 31, 46938)                    # credit-approval, credit-g, Is-this-a-good-customer
OLD_ROOT = f"{C.RQ1_RESULTS_DIR}/rq1_M{C.RQ1_M}_nq{C.RQ1_N_QUERIES}"


def conditions():
    return [c for c in R.plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS,
                                         exact=True)]


def queries_of(X_test, seed):
    q_idx = np.random.default_rng(seed).choice(len(X_test), size=min(C.RQ1_N_QUERIES, len(X_test)),
                                               replace=False)
    return q_idx, X_test[q_idx]


def rows_needed(base, Q) -> int:
    return int(sum(1 << len(R.active_features(base, x)) for x in Q))


def count_rows(load, datasets=DATASETS, seeds=C.RQ1_SEEDS) -> dict:
    """Rows the exact campaign scores, per dataset: explanations, and the decomposition terms at the
    reference size (f_m under baseline 0 and f_0 under baseline m, m >= 1)."""
    ref = R.reference_name(C.RQ1_REFERENCE_SIZE)
    out = {}
    for did in datasets:
        expl = cross = 0
        ks = []
        for seed in seeds:
            _, X_pool, y_pool, X_test, cat = load(did, seed)
            _, Q = queries_of(X_test, seed)
            for cond in conditions():
                ctx = R.draw_contexts(X_pool, y_pool, cond, C.RQ1_M, R.condition_rng(seed, did, cond.name))
                bases = [baseline_values(X, cat) for X, _, _ in ctx]
                for b in bases:
                    expl += rows_needed(b, Q)
                    ks += [len(R.active_features(b, x)) for x in Q]
                if cond.name == ref:
                    cross += sum(rows_needed(bases[0], Q) + rows_needed(b, Q) for b in bases[1:])
        out[str(did)] = {"d": int(X_pool.shape[1]), "explanation_rows": expl, "cross_rows": cross,
                         "k_median": float(np.median(ks)), "k_max": int(max(ks)), "k_min": int(min(ks)),
                         "full_enumeration_rows": len(ks) * 2 ** int(X_pool.shape[1])}
    out["total_rows"] = int(sum(v["explanation_rows"] + v["cross_rows"] for v in out.values()))
    return out


def _old_contexts(did, seed, cond):
    path = os.path.join(OLD_ROOT, str(did), f"seed{seed}", f"{cond}.jsonl")
    meta = json.load(open(os.path.join(OLD_ROOT, str(did), f"seed{seed}", f"{cond}.done.json")))
    recs = [json.loads(line) for line in open(path)]
    return meta, recs


def check(load, model_factory, timing: bool = True) -> dict:
    out = {"tolerance": TOL, "checks": {}}
    cond = R.Condition(R.reference_name(C.RQ1_REFERENCE_SIZE), "size", C.RQ1_REFERENCE_SIZE)

    def first_context(did, seed=11):
        _, X_pool, y_pool, X_test, cat = load(did, seed)
        q_idx, Q = queries_of(X_test, seed)
        X_c, y_c, idx = R.draw_contexts(X_pool, y_pool, cond, 1, R.condition_rng(seed, did, cond.name))[0]
        est = model_factory(cat).fit_estimator(X_c, y_c)
        return est, baseline_values(X_c, cat), Q, cat

    # full enumeration against the active path
    for did, nq in ((1480, None), (29, 3)):
        est, base, Q, _ = first_context(did)
        Q = Q if nq is None else Q[:nq]
        phi_full, prob_full = R._exact_phi(est, base, Q)
        phi, prob, ks = R._exact_phi_active(est, base, Q)
        null = Q == base[None, :]
        out["checks"][f"full_vs_active_{did}"] = {
            "queries": len(Q), "cells": int(null.size), "null_cells": int(null.sum()),
            "max_abs_diff_phi": float(np.abs(phi - phi_full).max()),
            "max_abs_diff_prob": float(np.abs(prob - prob_full).max()),
            "max_abs_full_phi_on_null_cells": float(np.abs(phi_full[null]).max()) if null.any() else None,
            "rows_full": int(len(Q) * 2 ** len(base)), "rows_active": int(sum(1 << k for k in ks)),
            "passes": bool(null.any() and np.abs(phi - phi_full).max() <= TOL
                           and np.abs(prob - prob_full).max() <= TOL)}

    # duplicated rows inside one call
    est, base, Q, _ = first_context(29)
    Z, _ = R.active_coalition_rows(base, Q[:3])
    rng = np.random.default_rng(0)
    dup = rng.choice(len(Z), size=200, replace=False)
    Zd = np.vstack([Z, Z[dup], np.repeat(Q[:1], 50, axis=0)])
    p = R.positive_proba(est, Zd)
    p_again = R.positive_proba(est, Z[::-1])[::-1]
    p_x = p[-50:]
    out["checks"]["duplicates"] = {
        "rows": int(len(Zd)), "repeated_rows": 250,
        "max_abs_diff_within_call": float(max(np.abs(p[len(Z):len(Z) + 200] - p[dup]).max(), np.ptp(p_x))),
        "max_abs_diff_other_composition": float(np.abs(p[:len(Z)] - p_again).max()),
        "passes": bool(np.abs(p[len(Z):len(Z) + 200] - p[dup]).max() == 0 and np.ptp(p_x) == 0
                       and np.abs(p[:len(Z)] - p_again).max() <= TOL)}

    # contexts and probabilities of the old campaign
    for did in DATASETS:
        _, X_pool, y_pool, X_test, cat = load(did, 11)
        q_idx, Q = queries_of(X_test, 11)
        meta, recs = _old_contexts(did, 11, cond.name)
        old_ctx = {r["m"]: r for r in recs if r["record"] == "context"}
        old_prob = {(r["m"], r["query"]): r["prob"] for r in recs if r["record"] == "explanation"}
        sha_equal = diff = 0
        worst = 0.0
        for m, (X_c, y_c, idx) in enumerate(R.draw_contexts(X_pool, y_pool, cond, C.RQ1_M,
                                                            R.condition_rng(11, did, cond.name))):
            sha = hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()
            sha_equal += sha == old_ctx[m]["index_sha256"]
            est = model_factory(cat).fit_estimator(X_c, y_c)
            _, prob, _ = R._exact_phi_active(est, baseline_values(X_c, cat), Q)
            d = np.abs(prob - np.array([old_prob[(m, q)] for q in range(len(Q))]))
            worst = max(worst, float(d.max()))
            diff += int((d > TOL).sum())
        out["checks"][f"reproduction_{did}"] = {
            "contexts": C.RQ1_M, "index_sha256_equal": sha_equal,
            "queries_equal": bool(list(map(int, q_idx)) == meta["query_test_index"]),
            "probabilities": C.RQ1_M * len(Q), "max_abs_diff_prob": worst, "over_tolerance": diff,
            "passes": bool(sha_equal == C.RQ1_M and diff == 0 and list(map(int, q_idx)) == meta["query_test_index"])}

    if timing:
        est, base, Q, _ = first_context(31)
        t0 = time.time()
        _, _, ks = R._exact_phi_active(est, base, Q)
        sec = time.time() - t0
        rows = int(sum(1 << k for k in ks))
        out["timing"] = {"dataset": 31, "context": "seed 11, size-0.50, m = 0 (fit excluded)",
                         "rows": rows, "seconds": round(sec, 3), "rows_per_second": round(rows / sec, 1)}
    out["passes"] = all(c["passes"] for c in out["checks"].values())
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-only", action="store_true", help="only count the rows to score (no model)")
    ap.add_argument("--reportable", action="store_true",
                    help=f"write to {C.RQ1_RESULTS_DIR}/ (measurement GPU only) instead of {C.RESULTS_DIR}/")
    args = ap.parse_args(argv)
    import json as _json
    from scripts.run_rq1 import LOCK, check_measurement_gpu, current_gpu, factories, make_loader
    from tools.run_manifest import write_manifest
    locked = {d["id"]: d for d in _json.load(open(LOCK))["datasets"]}
    load = make_loader(locked)
    rows = count_rows(load)
    if args.rows_only:
        print(json.dumps(rows, indent=2))
        return 0
    out_dir = C.RQ1_RESULTS_DIR if args.reportable else C.RESULTS_DIR
    if args.reportable:
        check_measurement_gpu(current_gpu())
    model_factory, _ = factories("tabpfn")
    result = check(load, model_factory)
    result["rows"] = rows
    if "timing" in result:
        rate = result["timing"]["rows_per_second"]
        result["projected_hours"] = {"estimate": round(rows["total_rows"] / rate / 3600, 2),
                                     "note": "rows of the plan divided by the rows per second of one credit-g "
                                             "context at size 0.50; fits and file writes not included"}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "exact_active_check.json"), "w") as f:
        json.dump(result, f, indent=2)
    write_manifest(out_dir, "exact_active_check", extra={"argv": sys.argv})
    for name, c in result["checks"].items():
        print(f"{name}: {'pass' if c['passes'] else 'FAIL'} {c}")
    if "projected_hours" in result:
        print(f"projected campaign time: {result['projected_hours']['estimate']} h (estimate)")
    return 0 if result["passes"] else 1


if __name__ == "__main__":
    sys.exit(main())
