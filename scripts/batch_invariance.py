"""
Does TabPFN score a row the same whatever other rows share its predict call, and at which
inference precision? Exact batched Shapley values and the batched permutation step both assume
it does. TabPFN's test rows attend to training rows only, so any dependence on the call is
numerical; this script measures how large it is and what it does to Shapley rankings.

For each pool (a synthetic one shaped like the timing probe, n = 500, d = 9, and diabetes, d = 8)
and each precision (fp16 autocast, float32), on one fitted context:
  repeat      the same 20 coalition rows scored twice, in one call each      (determinism)
  single      those 20 rows in one call against one row per call           (call size)
  companions  those 20 rows next to 20 different companions, equal call size (cross-row effect)
  shapley     exact Shapley values of 30 queries, every coalition of every query in one call
              against one call per query: largest |difference| and the number of queries whose
              importance ranking changes
  scale       median |difference| of the Shapley values between two half-pool contexts, the
              kind of change the study measures, to set the numerical differences against
  precision   largest |difference| of the Shapley values between the two precisions

Decision, fixed before the run: the precision used by the study must give single <= 1e-5 and
companions <= 1e-5 on both pools (the tolerance of the batch-independence stop rule).
Writes <results dir>/batch_invariance.json and run_meta_batch_invariance.json; no timings.

    python -m scripts.batch_invariance
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

import config as C
from scripts.run_round import BATCH_TOL
from src.context import resample_context
from src.exact_shapley import coalition_rows, shapley_from_game_values

PRECISIONS = ("autocast", "float32")
N_QUERIES = 30
N_PROBE = 20


def _max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


def _phi(pos, background, queries, categorical, per_query: bool) -> np.ndarray:
    d = background.shape[1]
    rows = coalition_rows(background, queries, categorical)
    if per_query:
        k = 2 ** d
        values = np.concatenate([pos(rows[q * k:(q + 1) * k]) for q in range(len(queries))])
    else:
        values = pos(rows)
    return shapley_from_game_values(np.asarray(values, dtype=float).reshape(len(queries), 2 ** d), d)


def _rank_changes(a: np.ndarray, b: np.ndarray) -> int:
    """Queries whose feature ranking by |phi| differs between two sets of Shapley values."""
    return int(sum(not np.array_equal(np.argsort(-np.abs(x), kind="stable"),
                                      np.argsort(-np.abs(y), kind="stable")) for x, y in zip(a, b)))


def measure_pool(X_pool, y_pool, queries, categorical, model_factory) -> dict:
    out, phis = {}, {}
    rng = np.random.default_rng(1)
    halves = [resample_context(X_pool, y_pool, 0.5, rng, stratified=True, bootstrap=False)
              for _ in range(2)]
    for precision in PRECISIONS:
        model = model_factory(precision, categorical)
        est = model.fit_estimator(X_pool, y_pool)
        pos = lambda Z: np.asarray(est.predict_proba(np.asarray(Z))[:, 1], dtype=float)
        rows = coalition_rows(X_pool, queries, categorical)
        probe, comp1, comp2 = rows[:N_PROBE], rows[N_PROBE:2 * N_PROBE], rows[2 * N_PROBE:3 * N_PROBE]
        batch = pos(probe)
        phi_all = _phi(pos, X_pool, queries, categorical, per_query=False)
        phi_per = _phi(pos, X_pool, queries, categorical, per_query=True)
        phis[precision] = phi_all
        half_phi = []
        for X_h, y_h in halves:
            est_h = model.fit_estimator(X_h, y_h)
            pos_h = lambda Z, e=est_h: np.asarray(e.predict_proba(np.asarray(Z))[:, 1], dtype=float)
            half_phi.append(_phi(pos_h, X_h, queries, categorical, per_query=False))
        scale = float(np.median(np.abs(half_phi[0] - half_phi[1])))
        r = {
            "repeat": _max_abs(batch, pos(probe)),
            "single": _max_abs(batch, [pos(x[None])[0] for x in probe]),
            "companions": _max_abs(pos(np.vstack([probe, comp1]))[:N_PROBE],
                                   pos(np.vstack([probe, comp2]))[:N_PROBE]),
            "shapley_max_abs_diff": _max_abs(phi_all, phi_per),
            "shapley_rank_changes": _rank_changes(phi_all, phi_per),
            "n_queries": int(len(queries)),
            "between_context_median_abs_diff": scale,
            "between_context_rank_changes": _rank_changes(*half_phi),
            "model": model.describe(),
        }
        r["shapley_diff_over_between_context"] = (r["shapley_max_abs_diff"] / scale) if scale > 0 else None
        r["passes"] = bool(r["single"] <= BATCH_TOL and r["companions"] <= BATCH_TOL)
        out[precision] = r
    out["precision_shapley_max_abs_diff"] = _max_abs(phis["autocast"], phis["float32"])
    out["precision_rank_changes"] = _rank_changes(phis["autocast"], phis["float32"])
    return out


def load_pools() -> dict:
    """{name: (X_pool, y_pool, queries, categorical)}: the timing-probe pool and diabetes."""
    from sklearn.datasets import make_classification
    from src.data import load_table, split_table
    X, y = make_classification(n_samples=500 + N_QUERIES, n_features=9, n_informative=4, random_state=0)
    pools = {"synthetic_n500_d9": (X[:500].astype(float), y[:500], X[500:].astype(float), None)}
    t = load_table(37)
    s = split_table(t, seed=11)
    q = np.random.default_rng(11).choice(len(s.X_test), size=N_QUERIES, replace=False)
    pools["diabetes_seed11"] = (s.X_train, s.y_train, s.X_test[q], t.categorical or None)
    return pools


def run(pools: dict, model_factory, out_dir: str, overwrite: bool = False) -> dict:
    path = os.path.join(out_dir, "batch_invariance.json")
    if os.path.exists(path) and not overwrite:
        raise SystemExit(f"refusing to overwrite the finished run {path} (pass --overwrite)")
    result = {"tolerance": BATCH_TOL, "precisions": list(PRECISIONS),
              "rule": "a precision passes when single <= tolerance and companions <= tolerance on every pool",
              "pools": {}}
    for name, (X_pool, y_pool, queries, categorical) in pools.items():
        result["pools"][name] = r = measure_pool(X_pool, y_pool, queries, categorical, model_factory)
        for p in PRECISIONS:
            m = r[p]
            print(f"{name:<18} {p:<9} repeat {m['repeat']:.2e}  single {m['single']:.2e}  "
                  f"companions {m['companions']:.2e}  shapley diff {m['shapley_max_abs_diff']:.2e} "
                  f"({m['shapley_rank_changes']}/{m['n_queries']} rankings changed; between two "
                  f"contexts: median {m['between_context_median_abs_diff']:.2e}, "
                  f"{m['between_context_rank_changes']}/{m['n_queries']} changed)  "
                  f"{'PASS' if m['passes'] else 'FAIL'}", flush=True)
    result["verdict"] = {p: all(result["pools"][n][p]["passes"] for n in pools) for p in PRECISIONS}
    os.makedirs(out_dir, exist_ok=True)
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"verdict {result['verdict']} -> {path}")
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--reportable", action="store_true",
                    help=f"write to {C.RQ1_RESULTS_DIR}/ instead of {C.RESULTS_DIR}/, on the measurement GPU only")
    args = ap.parse_args(argv)
    from src.models import TabPFNContextModel
    from tools.run_manifest import write_manifest
    out_dir = C.RQ1_RESULTS_DIR if args.reportable else C.RESULTS_DIR
    if args.reportable:
        from scripts.run_rq1 import check_measurement_gpu, current_gpu
        check_measurement_gpu(current_gpu())
    write_manifest(out_dir, "batch_invariance",
                   extra={"precisions": list(PRECISIONS), "n_queries": N_QUERIES, "n_probe_rows": N_PROBE})
    factory = lambda precision, categorical: TabPFNContextModel(
        inference_precision=precision, categorical_features_indices=categorical)
    run(load_pools(), factory, out_dir, overwrite=args.overwrite)
    return 0


if __name__ == "__main__":
    sys.exit(main())
