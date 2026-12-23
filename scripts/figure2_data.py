"""
Data of the figure on reversal rates and curvature ratios, computed from the stored explanations.

(a) per dataset and certificate level beta_{5,0}, beta_{5,1}, beta_{5,2}: the share of test contexts that
    reverse a pair, among the pairs certified at that level (K <= 0, 1, 2 dissenting calibration contexts).
(b) per dataset and model (TabPFN, NW, LR): the curvature ratio R = (D(1/4) - D(1/2)) / (D(1/2) - D(4/5))
    of D averaged over the seeds, and of each seed. A seed whose D does not decrease with the size has no
    curvature ratio in the sense of the law: it is kept, marked ordered = false.

    python -m scripts.figure2_data
Writes results-invariant/figure2/data.json; the drawing is done from that file.
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys

import numpy as np

import config as C

ANALYSIS = "results-invariant/rq1_analysis/r1_exact/per_query.csv"
CERT = "results-invariant/margin_certificate/r1_exact/summary.json"
REF = "results-invariant/l1_positive/analysis.json"
OUT = "results-invariant/figure2"
SIZES = ("size-0.25", "size-0.50", "size-0.80")
MODELS = {"TabPFN": None, "NW": "nw", "LR": "logreg"}
LEVELS = ("0.0671", "0.1875", "0.5000")


def curvature(D) -> tuple[float | None, bool]:
    """(R, ordered) of D at the three sizes, from the smallest context to the largest."""
    den = D[1] - D[2]
    return (float((D[0] - D[1]) / den) if den else None), bool(D[0] > D[1] > D[2])


def panel_b(D: dict) -> dict:
    """D[seed] = three distances -> R of the seed mean and of each seed."""
    seeds = sorted(D)
    R, ok = curvature(np.mean([D[s] for s in seeds], axis=0))
    per = {}
    for s in seeds:
        r, o = curvature(D[s])
        per[str(s)] = {"R": r, "ordered": o, "denominator": float(D[s][1] - D[s][2])}
    return {"R": R, "ordered": ok, "seeds": per}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    from scripts.report_numbers import DATASETS
    from tools.run_manifest import code_hash, git_state
    cert = json.load(open(CERT))["A3_sign"]["datasets"]
    a = {str(d): {lv: {"level": v["eps"], "certified": v["certified"],
                       "reversed_pct": 100 * v["J"] / v["certified_share"]}
                  for lv, v in cert[str(d)]["iid"]["levels"].items() if lv in LEVELS} for d in DATASETS}
    vals = {}
    for r in csv.DictReader(open(ANALYSIS)):
        if r["condition"] in SIZES:
            vals.setdefault((int(r["dataset_id"]), int(r["seed"]), r["condition"]), []).append(float(r["kendall_distance"]))
    ref = json.load(open(REF))["models"]
    b = {}
    for name, key in MODELS.items():
        for d in DATASETS:
            D = {s: [float(np.mean(vals[(d, s, c)])) if key is None else ref[key]["per_dataset"][str(d)]["per_seed"][str(s)][c]
                     for c in SIZES] for s in C.RQ1_SEEDS}
            b.setdefault(name, {})[str(d)] = panel_b(D)
    law = lambda p: ((3 ** p - 1) / (1 - 0.25 ** p))
    sq, var = law(0.5), law(1.0)
    mid = (sq + var) / 2
    runs = [(m, x) for m, ds in b.items() for v in ds.values() for x in v["seeds"].values()]
    refruns = [x for m, x in runs if m != "TabPFN" and x["ordered"]]
    refpairs = [v["R"] for m in ("NW", "LR") for v in b[m].values()]
    counts = {"runs": len(runs), "runs_ordered": int(sum(x["ordered"] for _, x in runs)),
              "ref_runs_ordered": len(refruns), "ref_runs_below_mid": int(sum(x["R"] < mid for x in refruns)),
              "ref_pairs": len(refpairs), "ref_pairs_below_sqrt": int(sum(r < sq for r in refpairs)),
              "ref_pairs_below_limit": int(sum(r < np.log(3) / np.log(4) for r in refpairs)),
              "tabpfn_R_min": min(v["R"] for v in b["TabPFN"].values()),
              "tabpfn_R_max": max(v["R"] for v in b["TabPFN"].values())}
    out = {"names": {str(d): s for d, s in DATASETS.items()}, "a": a, "b": b,
           "square_root_law": sq, "variance_law": var, "midpoint": mid, "limit": float(np.log(3) / np.log(4)),
           "counts": counts, "sources": [ANALYSIS, CERT, REF], "analysis": {**code_hash(), "commit": git_state()["commit"]}}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "data.json"), "w", newline="\n") as f:
        json.dump(out, f, indent=1)
    print(counts, {k: round(out[k], 4) for k in ("square_root_law", "variance_law", "midpoint", "limit")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
