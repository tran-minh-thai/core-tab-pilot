"""
Aggregate the pilot results across seeds (mean +/- std, bootstrap CI) and evaluate the
G0 gate. Reads from, and writes its report into, the directory selected by the current
PRESET.

    python -m scripts.evaluate_gate
"""
from __future__ import annotations
import glob, json, os
import numpy as np

import config as C
from src import stats as S
from src import gate as G


def _load(pattern):
    out = {}
    for fp in sorted(glob.glob(pattern)):
        seed = int(os.path.splitext(fp)[0].split("_")[-1])
        out[seed] = json.load(open(fp))
    return out


def aggregate_pilot_a(runs):
    """runs: {seed: [ {dataset_id, instability, ...}, ... ]}. Returns per-dataset rows
    pooled across seeds."""
    if not runs:
        return []
    ids = [r["dataset_id"] for r in next(iter(runs.values()))]
    per_dataset = []
    keys = ("instability", "top5_jaccard", "pred_instability", "explainer_instability",
            "query_confidence", "pred_prob_std")
    for i, did in enumerate(ids):
        collect = {k: [] for k in keys}
        for seed, res in runs.items():
            for k in keys:
                collect[k].append(res[i].get(k, float("nan")))
        row = {"dataset_id": did}
        for k, v in collect.items():
            row[k] = float(np.nanmedian(v))
            row[k + "_meanstd"] = S.mean_std(v)
        per_dataset.append(row)
    return per_dataset


def aggregate_pilot_b(runs):
    if not runs:
        return []
    ids = [r["dataset_id"] for r in next(iter(runs.values()))]
    per_dataset = []
    for i, did in enumerate(ids):
        fid = [runs[s][i]["fidelity"] for s in runs]
        spq = [runs[s][i]["sec_per_query"] for s in runs]
        per_dataset.append({"dataset_id": did, "fidelity": float(np.nanmedian(fid)),
                            "fidelity_meanstd": S.mean_std(fid),
                            "sec_per_query_meanstd": S.mean_std(spq)})
    return per_dataset


def main(results_dir=None):
    results_dir = results_dir or C.RESULTS_DIR
    a = aggregate_pilot_a(_load(os.path.join(results_dir, "pilot_a_*.json")))
    b = aggregate_pilot_b(_load(os.path.join(results_dir, "pilot_b_*.json")))

    report = {"preset": C.PRESET, "results_dir": results_dir,
              "pilot_a": a, "pilot_b": b, "gates": {}}
    if a:
        report["gates"]["G0_A"] = G.eval_g0_a(a)
    if b:
        report["gates"]["G0_B"] = G.eval_g0_b(b)

    # G0-repro is filled in from a separate reproduction run, when one exists
    repro_fp = os.path.join(results_dir, "g0_repro.json")
    if os.path.exists(repro_fp):
        rp = json.load(open(repro_fp))
        report["gates"]["G0_repro"] = G.eval_g0_repro(rp["reported_acc"], rp["reproduced_acc"])

    subgates = [v for k, v in report["gates"].items()]
    if subgates:
        report["gates"]["G0_overall"] = G.overall(*subgates)

    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, "g0_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"=== G0 REPORT (preset={C.PRESET}, dir={results_dir}) ===")
    if not report["gates"]:
        print("  no pilot_a_*.json or pilot_b_*.json found - nothing was evaluated")
    for k, v in report["gates"].items():
        mark = "PASS" if v.get("pass") else "FAIL"
        print(f"  {k}: {mark}", v.get("decision", ""))
    print(f"Details: {os.path.join(results_dir, 'g0_report.json')}")


if __name__ == "__main__":
    main()
