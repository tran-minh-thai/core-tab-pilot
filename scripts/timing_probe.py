"""
Measure the real cost of TabPFN + shapiq + W-Araucana on a small synthetic workload, then
extrapolate the total pilot cost under the current configuration. Run this BEFORE
committing to a full run.

The output suggests a value for config.G0_B_TIME_BUDGET_SEC and indicates whether N_QUERIES
needs to be reduced.

    python -m scripts.timing_probe --n 800 --d 30 --k 5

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800, help="size of the synthetic context pool")
    ap.add_argument("--d", type=int, default=30, help="number of features")
    ap.add_argument("--k", type=int, default=5, help="number of queries to time")
    args = ap.parse_args()

    X, y = make_classification(n_samples=args.n + 50, n_features=args.d,
                               n_informative=max(4, args.d // 3), random_state=0)
    X = X.astype(float); y = y.astype(int)
    Xpool, ypool, queries = X[:args.n], y[:args.n], X[args.n:args.n + args.k]

    model = TabPFNContextModel()
    print(f"Probe: n={args.n} d={args.d} k={args.k}. Initialising TabPFN "
          f"(the first run downloads the weights)...")

    # ---- Pilot A: one shapiq explanation per query (one resample) ----
    est = model.fit_estimator(Xpool, ypool)
    expl = ShapiqTabPFNExplainer(method="impute", max_budget=C.SHAP_MAX_BUDGET, random_state=11)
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
    est_a_resample = t_a * C.N_DATASETS_PILOT_A * C.N_QUERIES * C.M_RESAMPLES * n_seeds
    est_a_ctrl = t_a * C.N_DATASETS_PILOT_A * C.CTRL_N_QUERIES * C.K_EXPLAINER * n_seeds
    est_a = est_a_resample + est_a_ctrl
    est_b = t_b * C.N_DATASETS_PILOT_B * C.N_QUERIES * n_seeds * 2   # V1 + V2

    print("\n===== MEASURED =====")
    print(f"  Pilot A: {t_a:.3f} s per (query x resample)")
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
    out_dir = C.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)
    out_fp = os.path.join(out_dir, "timing_probe.json")
    json.dump({"t_a_per_q_resample": t_a, "t_b_per_q": t_b,
               "measured_preset": C.PRESET, "reportable": C.PRESET != "probe",
               "shap_budget": C.SHAP_MAX_BUDGET,
               "perm_repeats": C.N_PERM_REPEATS, "n_neighborhood": C.N_NEIGHBORHOOD,
               "probe_n": args.n, "probe_d": args.d},
              open(out_fp, "w"), indent=2)
    print(f"  -> {out_fp} (used by: python -m scripts.feasibility_pro)")


if __name__ == "__main__":
    main()
