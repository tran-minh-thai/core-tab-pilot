"""
Projected GPU hours of the RQ1 plan, from the timing probes. An EXTRAPOLATION, for planning only.

Unit costs are read from the float32 timing probes (synthetic pools of 500 and 700 rows):
  fit          seconds per TabPFN fit, at d = 9
  row          seconds per scored row of an exact-Shapley call (d = 9, 500 context rows)
  shapiq(d)    seconds per approximate explanation, measured at d = 9 and d = 20, linear in d
               between and beyond them
Assumed and not measured: that the cost of a scored row does not depend on the context size or
on d, and that shapiq time is linear in d past 20. The runner's chunk timings replace all of
these once a run has been made outside the probe preset.

    python -m scripts.rq1_cost
    python -m scripts.rq1_cost --cross-terms all --exact-max-d 13 --n-queries 20
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import config as C
from src.rq1 import plan_conditions, reference_name, wants_cross_terms

PROBES = {"d9": "timing_probe_impute_float32_n500_d9.json", "d20": "timing_probe_impute_float32_n700_d20.json"}


def unit_costs(results_dir: str) -> dict:
    t9 = json.load(open(os.path.join(results_dir, PROBES["d9"])))
    t20 = json.load(open(os.path.join(results_dir, PROBES["d20"])))
    return {"fit": t9["t_fit"], "row": t9["t_exact_batch_all_queries"] / t9["exact_rows"],
            "shap9": t9["t_a_per_q_resample"], "shap20": t20["t_a_per_q_resample"]}


def shap_seconds(u: dict, d: int) -> float:
    return u["shap9"] + (u["shap20"] - u["shap9"]) * (d - 9) / (20 - 9)


def chunk_seconds(u: dict, cond, d: int, M: int, n_queries: int, exact: bool, cross: bool) -> float:
    """Seconds of one chunk: fits, then either exact calls or approximate explanations."""
    if cond.kind == "explainer":
        return u["fit"] + M * n_queries * shap_seconds(u, d)
    if exact:
        calls = M + (2 * (M - 1) if cross else 0)
        return M * u["fit"] + calls * n_queries * 2 ** d * u["row"]
    return M * u["fit"] + M * n_queries * shap_seconds(u, d)


def project(datasets, u, seeds, M, n_queries, exact_max_d, cross_terms) -> list[dict]:
    rows = []
    for ds in datasets:
        exact = ds["d"] <= exact_max_d
        conds = plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS, exact,
                                bootstrap=ds["id"] in C.RQ1_BOOTSTRAP_DATASETS)
        ref = reference_name(C.RQ1_REFERENCE_SIZE)
        sec = sum(chunk_seconds(u, c, ds["d"], M, n_queries, exact,
                                cross=exact and wants_cross_terms(c, cross_terms, ref))
                  for c in conds) * len(seeds)
        rows.append({"id": ds["id"], "name": ds["name"], "d": ds["d"], "shapley": "exact" if exact else "approximate",
                     "chunks": len(conds) * len(seeds), "hours": sec / 3600})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cross-terms", choices=["all", "reference", "none"], default=C.RQ1_CROSS_TERMS)
    ap.add_argument("--exact-max-d", type=int, default=C.RQ1_EXACT_MAX_D)
    ap.add_argument("--n-queries", type=int, default=C.RQ1_N_QUERIES)
    ap.add_argument("--m", type=int, default=C.RQ1_M)
    ap.add_argument("--results", default="results-probe", help="directory holding the timing probes")
    args = ap.parse_args(argv)
    u = unit_costs(args.results)
    datasets = json.load(open(os.path.join(C.INVARIANT_DIR, "locked_datasets_v2.json")))["datasets"]
    rows = project(datasets, u, C.RQ1_SEEDS, args.m, args.n_queries, args.exact_max_d, args.cross_terms)
    print(f"EXTRAPOLATION from timing probes (T4, float32): fit {u['fit']:.2f} s, exact {u['row'] * 1e3:.3f} ms/row, "
          f"shapiq {u['shap9']:.2f} s at d=9 and {u['shap20']:.2f} s at d=20")
    print(f"plan: seeds {list(C.RQ1_SEEDS)}, M {args.m}, queries {args.n_queries}, exact up to d={args.exact_max_d}, "
          f"cross terms {args.cross_terms}")
    for r in rows:
        print(f"  {r['id']:>6} {r['name'][:30]:<31} d={r['d']:<3} {r['shapley']:<11} {r['chunks']:>3} chunks  {r['hours']:6.2f} h")
    print(f"  total {sum(r['hours'] for r in rows):.1f} h over {sum(r['chunks'] for r in rows)} chunks")
    return 0


if __name__ == "__main__":
    sys.exit(main())
