"""
Measure the real cost of TabPFN + shapiq + W-Araucana on a small synthetic workload, then
extrapolate the total pilot cost under the current configuration. Run this BEFORE
committing to a full run.

The output suggests a value for config.G0_B_TIME_BUDGET_SEC and indicates whether N_QUERIES
needs to be reduced.

    python -m scripts.timing_probe --n 800 --d 30 --k 5
    python -m scripts.timing_probe --shap-removal recontextualize --k 1

The Shapley removal paradigm defaults to config.SHAP_REMOVAL and the inference precision to
config.TABPFN_INFERENCE_PRECISION; the result is written to
<results dir>/timing_probe_<paradigm>_<precision>_n<n>_d<d>.json, so probes of different
paradigms, precisions or problem sizes, and the Phase 0 file timing_probe.json, never overwrite
each other.

Timings measured under PRESET="probe" are a FEASIBILITY PROJECTION, not a benchmark: the
written file records reportable=false in that case.
"""
from __future__ import annotations
import argparse, time, json, os
import numpy as np
from sklearn.datasets import make_classification

import config as C
from src.models import TabPFNContextModel
from src.explainers import ShapiqTabPFNExplainer
from src import pilot_core as PC
from src.exact_shapley import coalition_rows, exact_shapley_values
from tools.run_manifest import write_manifest


def probe_tag(shap_removal: str, precision: str, n: int, d: int) -> str:
    """One file per paradigm, precision and problem size."""
    return f"{shap_removal}_{precision}_n{n}_d{d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800, help="size of the synthetic context pool")
    ap.add_argument("--d", type=int, default=30, help="number of features")
    ap.add_argument("--k", type=int, default=5, help="number of queries to time")
    ap.add_argument("--shap-removal", choices=C.SHAP_REMOVAL_CHOICES, default=C.SHAP_REMOVAL,
                    help="Shapley feature-removal paradigm to time (default: config)")
    ap.add_argument("--precision", choices=C.TABPFN_PRECISION_CHOICES,
                    default=C.TABPFN_INFERENCE_PRECISION,
                    help="TabPFN inference precision (default: config)")
    args = ap.parse_args()
    out_dir = C.RESULTS_DIR
    tag = probe_tag(args.shap_removal, args.precision, args.n, args.d)
    write_manifest(out_dir, f"timing_probe_{tag}",
                   extra={"n": args.n, "d": args.d, "k": args.k,
                          "shap_removal": args.shap_removal, "inference_precision": args.precision})

    X, y = make_classification(n_samples=args.n + 50, n_features=args.d,
                               n_informative=max(4, args.d // 3), random_state=0)
    X = X.astype(float); y = y.astype(int)
    Xpool, ypool, queries = X[:args.n], y[:args.n], X[args.n:args.n + args.k]

    model = TabPFNContextModel(passthrough_inf=(args.shap_removal == "inf"),
                               inference_precision=args.precision)
    print(f"Probe: n={args.n} d={args.d} k={args.k}. Initialising TabPFN "
          f"(the first run downloads the weights)...")

    # ---- Fitting TabPFN on one context C, timed on its own ----
    # The first fit also loads the weights, so it is reported apart; t_fit is the median of
    # the following fits. The explanation timing below EXCLUDES the fit, so a design that
    # fits one model per (query, C) costs t_fit + t_a per explanation, while one that fits
    # each C once and explains every query on it costs t_fit per C plus t_a per explanation.
    fit_times = []
    for _ in range(4):
        t0 = time.time()
        est = model.fit_estimator(Xpool, ypool)
        fit_times.append(time.time() - t0)
    t_fit_first, t_fit = fit_times[0], float(np.median(fit_times[1:]))

    # ---- Exact Shapley values for all k queries from one batched call (small d only) ----
    # Valid only if TabPFN scores each test row independently of the other rows in the batch,
    # so that is checked first: the same rows scored one at a time must give the same values.
    t_exact = batch_maxdiff = None
    exact_rows = args.k * 2 ** args.d
    pos = lambda Z: est.predict_proba(np.asarray(Z))[:, 1]
    if exact_rows <= 300_000:
        probe_rows = coalition_rows(Xpool, queries)[:20]
        one_by_one = np.array([pos(r[None])[0] for r in probe_rows])
        batch_maxdiff = float(np.abs(pos(probe_rows) - one_by_one).max())
        t0 = time.time()
        _ = exact_shapley_values(pos, Xpool, queries)
        t_exact = time.time() - t0
    else:
        print(f"  (exact batched SHAP skipped: {exact_rows:,} rows for d={args.d})")

    # ---- Pilot A: one shapiq explanation per query (one resample) ----
    expl = ShapiqTabPFNExplainer(method=args.shap_removal, max_budget=C.SHAP_MAX_BUDGET,
                                 random_state=11)
    t0 = time.time()
    for x in queries:
        _ = expl.attribute(est, Xpool, ypool, x)
    t_a = (time.time() - t0) / args.k     # seconds per (query x resample)

    # ---- Pilot B: W-Araucana V2 (weighted) per query ----
    t0 = time.time()
    _ = PC.waraucana_orig_dataset(model, Xpool, ypool, queries,
                                  [f"f{i}" for i in range(args.d)],
                                  use_weighting=True, use_smote=False, seed=11)
    t_b = (time.time() - t0) / args.k     # seconds per query, including compute_local_weights

    # ---- Extrapolate to the configured run ----
    n_seeds = len(C.SEEDS)
    # run_pilot_a fits one model per (query, C), so each resampling unit pays t_fit + t_a;
    # the fixed-context control fits once per dataset and seed.
    est_a_resample = (t_fit + t_a) * C.N_DATASETS_PILOT_A * C.N_QUERIES * C.M_RESAMPLES * n_seeds
    est_a_ctrl = t_a * C.N_DATASETS_PILOT_A * C.CTRL_N_QUERIES * C.K_EXPLAINER * n_seeds
    est_a = est_a_resample + est_a_ctrl
    est_b = t_b * C.N_DATASETS_PILOT_B * C.N_QUERIES * n_seeds * 2   # V1 + V2

    print("\n===== MEASURED =====")
    print(f"  TabPFN fit on one context: {t_fit:.3f} s (first fit, with weight loading: "
          f"{t_fit_first:.3f} s)")
    print(f"  Pilot A: {t_a:.3f} s per (query x resample) excluding the fit, "
          f"removal={args.shap_removal}")
    if t_exact is not None:
        print(f"  Exact batched SHAP: {t_exact:.3f} s for all {args.k} queries in one call "
              f"({exact_rows:,} rows); batch vs one-by-one max |diff| = {batch_maxdiff:.2e}")
    print(f"  Pilot B: {t_b:.3f} s per query (including permutation_importance)")
    print(f"\n===== EXTRAPOLATED (preset={C.PRESET}) =====")
    print(f"  Pilot A total ~ {est_a/3600:.1f} h "
          f"(resampling {est_a_resample/3600:.1f} h + fixed-context control {est_a_ctrl/3600:.1f} h)")
    print(f"  Pilot B total ~ {est_b/3600:.1f} h "
          f"({C.N_DATASETS_PILOT_B} datasets x {C.N_QUERIES} queries x {n_seeds} seed(s) x 2 variants)")
    print(f"\n  Suggested config.G0_B_TIME_BUDGET_SEC ~ {t_b*1.5:.2f} "
          f"(1.5x the measured time per query)")
    if est_a/3600 > 3 or est_b/3600 > 3:
        target_q = int(C.N_QUERIES * 3 * 3600 / max(est_a, est_b))
        print(f"  [!] Over ~3 h per session. Consider N_QUERIES ~ {max(10,target_q)} for the "
              f"first pass, or run one seed at a time and checkpoint.")

    # Saved so feasibility_pro.py can project onto the confirmatory configuration.
    os.makedirs(out_dir, exist_ok=True)
    out_fp = os.path.join(out_dir, f"timing_probe_{tag}.json")
    json.dump({"t_a_per_q_resample": t_a, "t_b_per_q": t_b,
               "t_fit": t_fit, "t_fit_first": t_fit_first,
               "t_exact_batch_all_queries": t_exact, "exact_rows": exact_rows, "k_queries": args.k,
               "batch_vs_single_maxdiff": batch_maxdiff,
               "measured_preset": C.PRESET, "reportable": C.PRESET != "probe",
               "shap_removal": args.shap_removal, "shap_approximator": expl.last_approximator,
               "wa_batched_permutation": C.WA_BATCHED_PERMUTATION,
               "tabpfn_model_version": model.model_version,
               "tabpfn_checkpoint": model.checkpoint,
               "inference_precision": model.inference_precision,
               "shap_budget": C.SHAP_MAX_BUDGET,
               "perm_repeats": C.N_PERM_REPEATS, "n_neighborhood": C.N_NEIGHBORHOOD,
               "probe_n": args.n, "probe_d": args.d},
              open(out_fp, "w"), indent=2)
    print(f"  -> {out_fp} (used by: python -m scripts.feasibility_pro)")


if __name__ == "__main__":
    main()
