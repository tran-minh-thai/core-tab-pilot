"""
Does sampling the context WITHOUT replacement at half the pool reproduce the between-context
variability of the bootstrap at the full pool, for the Shapley rankings of TabPFN?

Two arms, same queries, same number M of contexts per (dataset, seed):
  bootstrap_full   stratified bootstrap, |C| = pool            (the Phase 0 scheme)
  subsample_half   stratified sampling without replacement, |C| = pool / 2

Why these two. Seen as a reweighting of the pool rows, both give every row a weight with mean 1
and variance 1 (bootstrap: multinomial counts, variance 1 - 1/n; half sample: 0 or 2, variance
1), so any statistic LINEAR in the context, e.g. the context mean used as the imputation
baseline, has the same between-context variance under both. Rankings of Shapley values are not
linear in the context. This script measures whether the equality carries over to them, on
datasets small enough (d <= 12) for exact Shapley values, so that no approximation noise enters
the comparison. The bootstrap arm additionally contains repeated rows; the subsample arm never
does.

Unit of inference: the seed. All queries of one (dataset, seed, arm) share the same M contexts
(one TabPFN fit per context explains every query), so queries within a seed are not independent
replicates. Each seed has its own train/test split, its own queries and its own contexts in both
arms, so seeds are. Per seed the paired difference D = mean over queries of (W_boot - W_sub) is
computed; the decision uses the t interval of D across seeds, with the pre-registered rule in
verdict() below, fixed before any TabPFN result existed.

Data: the locked tables (results-invariant/locked_datasets_v2.json), loaded, split and prepared
exactly as the RQ1 runner does (train-only imputation and standardisation, column types decided
once on the training pool), so the check runs on the same rows the campaign explains.

Outputs, in the reportable tree on the measurement GPU (results/), or in the probe tree with
--probe or a stand-in model:
  <label>_queries.jsonl   one line per (dataset, seed, arm, query): W, mean pairwise Spearman,
                          prediction mean and variance, and the raw M Shapley vectors
  <label>_contexts.jsonl  one line per (dataset, seed, arm, context): size, distinct-row
                          fraction, largest multiplicity
  <label>_summary.json    per dataset: the per-seed differences, their interval and the verdict
  run_meta_<label>.json   the run manifest
where <label> = resampling_check_M<M>_nq<queries>_s<seeds>.

    python -m scripts.resampling_check                    # the pre-registered configuration
    python -m scripts.resampling_check --probe            # the same, into the probe tree
    python -m scripts.resampling_check --model sklearn    # pipeline check without TabPFN
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np
from scipy import stats

import config as C
from scripts.run_round import BATCH_TOL
from src.context import resample_context
from src.exact_shapley import coalition_rows, shapley_from_game_values
from src.metrics import kendalls_w, mean_pairwise_spearman

ARMS = {"bootstrap_full": (1.0, True), "subsample_half": (0.5, False)}   # name -> (frac, bootstrap)
DATASETS = {1464: "blood-transfusion-service-center", 37: "diabetes"}
# 20 seeds: a pipeline run with a logistic-regression stand-in on these two datasets gave a
# 95% half-width of about 0.03 for mean(W_boot - W_sub) with 10 seeds, too wide to separate a
# small difference from the 0.05 margin; 20 seeds narrow it by about 1.5x.
SEEDS = list(range(11, 221, 11))
N_QUERIES = 20
M_CONTEXTS = 10                 # the M of the main RQ1 design, so W is on the same scale
MAX_EXACT_D = 12

# Pre-registered decision rule (see verdict()).
DELTA_W = 0.05                  # margin of practical equivalence for Kendall's W
FLOOR_INSTABILITY = 0.02        # below this 1 - W in both arms there is nothing to compare
EFFICIENCY_TOL = 1e-8           # |sum(phi) - (f(x) - f(baseline))|, a property of exact Shapley


def verdict(lo: float, hi: float, instability_boot: float, instability_sub: float) -> str:
    """Pre-registered reading of the interval [lo, hi] of mean(W_boot - W_sub) across seeds."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return "inconclusive: no interval (fewer than two usable seeds)"
    if max(instability_boot, instability_sub) < FLOOR_INSTABILITY:
        return "not testable: rankings are (almost) identical in both arms"
    if -DELTA_W <= lo and hi <= DELTA_W:
        return "equivalent"
    if hi < 0:
        return "bootstrap less stable"
    if lo > 0:
        return "bootstrap more stable"
    return "inconclusive"


def interval(values) -> tuple[float, float, float, int]:
    """Mean and two-sided 95% t interval over the finite values, and their count."""
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=float)
    if v.size < 2:
        return (float(v.mean()) if v.size else float("nan")), float("nan"), float("nan"), int(v.size)
    half = stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
    return float(v.mean()), float(v.mean() - half), float(v.mean() + half), int(v.size)


def explain_contexts(model, X_pool, y_pool, queries, frac, bootstrap, M, rng, batch_check, categorical=None):
    """Fit one model per context and explain every query on it with exact Shapley values.

    Returns phi (M, n_queries, d), prob (M, n_queries), and one statistics row per context."""
    d = X_pool.shape[1]
    phis, probs, ctx = [], [], []
    for _ in range(M):
        X_C, y_C, idx = resample_context(X_pool, y_pool, frac, rng, stratified=True,
                                         bootstrap=bootstrap, return_index=True)
        est = model.fit_estimator(X_C, y_C)
        pos = lambda Z: np.asarray(est.predict_proba(np.asarray(Z))[:, 1], dtype=float)
        rows = coalition_rows(X_C, queries, categorical)
        if batch_check is not None and "maxdiff" not in batch_check:
            probe = rows[:20]
            one_by_one = np.array([pos(r[None])[0] for r in probe])
            batch_check["maxdiff"] = float(np.abs(pos(probe) - one_by_one).max())
            if not batch_check["maxdiff"] <= BATCH_TOL:
                raise SystemExit(f"STOP: batch vs one-by-one max |diff| = {batch_check['maxdiff']:.3e} "
                                 f"> {BATCH_TOL:.0e}; exact batched Shapley values are not valid")
        values = pos(rows).reshape(len(queries), 2 ** d)
        phi = shapley_from_game_values(values, d)
        # Efficiency: the values must add up to f(x) - f(baseline) exactly (last coalition = all
        # features present, first = none). A failure means the game or the weights are wrong.
        eff = float(np.abs(phi.sum(axis=1) - (values[:, -1] - values[:, 0])).max())
        if eff > EFFICIENCY_TOL:
            raise SystemExit(f"STOP: Shapley efficiency violated by {eff:.3e}")
        counts = np.bincount(idx, minlength=len(X_pool))
        phis.append(phi); probs.append(values[:, -1])
        ctx.append({"size": int(len(idx)), "distinct_fraction": float((counts > 0).sum() / len(idx)),
                    "max_multiplicity": int(counts.max()), "efficiency_maxdiff": eff})
    return np.stack(phis), np.stack(probs), ctx


def run_check(datasets: dict, load, model_factory, seeds, n_queries: int, M: int, out_dir: str, label: str,
              overwrite: bool = False) -> dict:
    """datasets: {dataset_id: name}; load(did, seed) -> (table_sha256, X_pool, y_pool, X_test,
    categorical) as for the RQ1 runner; model_factory(categorical) -> context model. Writes the
    three output files and returns the summary."""
    paths = {k: os.path.join(out_dir, f"{label}_{k}") for k in
             ("queries.jsonl", "contexts.jsonl", "summary.json")}
    # The summary is written last, so it marks a finished run: that is never overwritten by
    # accident. Record files without a summary are the remains of an interrupted run and are
    # replaced, with a note, so that repeating the command after a crash just works.
    if os.path.exists(paths["summary.json"]) and not overwrite:
        raise SystemExit(f"refusing to overwrite the finished run {paths['summary.json']} "
                         f"(pass --overwrite to replace it deliberately)")
    partial = [p for k, p in paths.items() if k != "summary.json" and os.path.exists(p)]
    if partial and not overwrite:
        print(f"replacing the records of an interrupted run: {', '.join(partial)}", flush=True)
    os.makedirs(out_dir, exist_ok=True)
    batch_check = {}
    summary = {"label": label, "arms": {a: {"frac": f, "bootstrap": b} for a, (f, b) in ARMS.items()},
               "seeds": list(seeds), "n_queries": n_queries, "M": M,
               "rule": {"delta_w": DELTA_W, "floor_instability": FLOOR_INSTABILITY,
                        "interval": "two-sided 95% t interval of per-seed mean(W_boot - W_sub)"},
               "datasets": {}}
    with open(paths["queries.jsonl"], "w") as fq, open(paths["contexts.jsonl"], "w") as fc:
        for did, name in datasets.items():
            per_seed, tables = [], set()
            for seed in seeds:
                sha, Xtr, ytr, Xte, categorical = load(did, seed)
                tables.add(sha)
                d = Xtr.shape[1]
                if d > MAX_EXACT_D:
                    raise SystemExit(f"{name}: d = {d} > {MAX_EXACT_D}, exact Shapley values infeasible")
                model = model_factory(categorical)
                q_idx = np.random.default_rng(seed).choice(len(Xte), size=min(n_queries, len(Xte)),
                                                           replace=False)      # as pick_queries
                queries = Xte[q_idx]
                natural_dup = 1.0 - len(np.unique(Xtr, axis=0)) / len(Xtr)
                arm_out = {}
                for arm_i, (arm, (frac, boot)) in enumerate(ARMS.items()):
                    rng = np.random.default_rng([seed, did, arm_i])
                    phi, prob, ctx = explain_contexts(model, Xtr, ytr, queries, frac, boot, M, rng,
                                                      batch_check, categorical)
                    for m, row in enumerate(ctx):
                        fc.write(json.dumps({"dataset_id": did, "seed": seed, "arm": arm,
                                             "context": m, **row}) + "\n")
                    W = np.array([kendalls_w(phi[:, q, :]) for q in range(len(queries))])
                    var = prob.var(axis=0, ddof=1)
                    for q in range(len(queries)):
                        fq.write(json.dumps({
                            "dataset_id": did, "seed": seed, "arm": arm,
                            "query_test_index": int(q_idx[q]), "W": float(W[q]),
                            "rho_bar": mean_pairwise_spearman(phi[:, q, :]),
                            "pred_mean": float(prob[:, q].mean()), "pred_var": float(var[q]),
                            "phi": phi[:, q, :].tolist(), "prob": prob[:, q].tolist()}) + "\n")
                    arm_out[arm] = {"W": W, "var": var, "ctx": ctx}
                both = np.isfinite(arm_out["bootstrap_full"]["W"]) & np.isfinite(arm_out["subsample_half"]["W"])
                vb, vs = arm_out["bootstrap_full"]["var"], arm_out["subsample_half"]["var"]
                pos_var = (vb > 0) & (vs > 0)
                per_seed.append({
                    "seed": seed, "pool": int(len(Xtr)), "natural_duplicate_fraction": float(natural_dup),
                    "n_queries": int(len(queries)), "n_query_pairs_used": int(both.sum()),
                    "D": float(np.mean(arm_out["bootstrap_full"]["W"][both] - arm_out["subsample_half"]["W"][both]))
                         if both.any() else float("nan"),
                    "instability_boot": float(np.mean(1 - arm_out["bootstrap_full"]["W"][both])) if both.any() else float("nan"),
                    "instability_sub": float(np.mean(1 - arm_out["subsample_half"]["W"][both])) if both.any() else float("nan"),
                    "log_pred_var_ratio": float(np.mean(np.log(vb[pos_var] / vs[pos_var]))) if pos_var.any() else float("nan"),
                    "n_pred_var_pairs_used": int(pos_var.sum()),
                    "boot_distinct_fraction": float(np.mean([c["distinct_fraction"] for c in arm_out["bootstrap_full"]["ctx"]])),
                    "sub_distinct_fraction": float(np.mean([c["distinct_fraction"] for c in arm_out["subsample_half"]["ctx"]])),
                })
            mean_d, lo, hi, n_used = interval([s["D"] for s in per_seed])
            i_boot = float(np.nanmean([s["instability_boot"] for s in per_seed]))
            i_sub = float(np.nanmean([s["instability_sub"] for s in per_seed]))
            lr, lr_lo, lr_hi, lr_n = interval([s["log_pred_var_ratio"] for s in per_seed])
            summary["datasets"][str(did)] = {
                "name": name, "d": int(d), "table_sha256": sorted(tables),
                "seeds_used": n_used, "seeds_total": len(per_seed),
                "mean_D": mean_d, "D_ci95": [lo, hi],
                "seeds_with_D_negative": int(sum(s["D"] < 0 for s in per_seed if np.isfinite(s["D"]))),
                "instability_boot": i_boot, "instability_sub": i_sub,
                "pred_var_ratio": float(np.exp(lr)), "pred_var_ratio_ci95": [float(np.exp(lr_lo)), float(np.exp(lr_hi))],
                "pred_var_seeds_used": lr_n,
                "verdict": verdict(lo, hi, i_boot, i_sub),
                "per_seed": per_seed,
            }
            r = summary["datasets"][str(did)]
            print(f"{name}: mean(W_boot - W_sub) = {mean_d:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}] over "
                  f"{n_used}/{len(per_seed)} seeds; 1 - W: boot {i_boot:.4f}, sub {i_sub:.4f}; "
                  f"prediction variance ratio {r['pred_var_ratio']:.3f} -> {r['verdict']}", flush=True)
    summary["batch_vs_single_maxdiff"] = batch_check.get("maxdiff")
    with open(paths["summary.json"], "w") as f:
        json.dump(summary, f, indent=2)
    print(f"wrote {', '.join(paths.values())}")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabpfn", "sklearn"], default="tabpfn",
                    help="sklearn: logistic regression stand-in, for checking the pipeline only")
    ap.add_argument("--probe", action="store_true",
                    help=f"write to {C.RESULTS_DIR}/ instead of the reportable {C.RQ1_RESULTS_DIR}/")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-fingerprint", action="store_true",
                    help="turn off TabPFN's fingerprint column (output label suffix _nofp)")
    args = ap.parse_args(argv)
    fingerprint = not args.no_fingerprint
    from scripts.run_rq1 import LOCK, check_measurement_gpu, current_gpu, factories, make_loader
    from tools.run_manifest import write_manifest
    reportable = args.model == "tabpfn" and not args.probe
    if reportable:
        check_measurement_gpu(current_gpu())
    out_dir = C.RQ1_RESULTS_DIR if reportable else C.RESULTS_DIR
    label = out_label(args.model, fingerprint)
    locked = {d["id"]: d for d in json.load(open(LOCK))["datasets"]}
    model_factory = factories(args.model, fingerprint)[0]
    write_manifest(out_dir, label, extra={"datasets": DATASETS, "seeds": SEEDS, "n_queries": N_QUERIES,
                                          "M": M_CONTEXTS, "arms": ARMS, "model": model_factory([]).describe(),
                                          "lock": LOCK, "reportable": reportable, "fingerprint": fingerprint})
    run_check(DATASETS, make_loader(locked), model_factory, SEEDS, N_QUERIES, M_CONTEXTS, out_dir, label,
              overwrite=args.overwrite)
    return 0


def out_label(model: str = "tabpfn", fingerprint: bool = True) -> str:
    return (f"resampling_check_M{M_CONTEXTS}_nq{N_QUERIES}_s{len(SEEDS)}" + ("" if model == "tabpfn" else f"_{model}")
            + ("" if fingerprint else "_nofp"))


if __name__ == "__main__":
    sys.exit(main())
