"""
How much do TabPFN's explanations move when the context keeps its content but doubles its
evidence (every row twice), compared with a context of other content? Descriptive, registered
before its data (2026-10-02); read from the reportable duplication checks of every seed,
results/duplication_check_s<seed>.json, made with TabPFN's default configuration.

Per (dataset, seed), on the Shapley vectors where they are exact and on the probabilities
otherwise (as the duplication check decides):
  evidence_ratio   median over queries of the change made by doubling the context, divided by the
                   median over queries of the change made by another context of the same size
  half_ratio       the same for repeating half of the rows
  doubled_abs, other_abs   the two medians themselves
  ranking_changed  share of queries whose |phi| ranking changes when the context is doubled (exact
                   Shapley only), next to the same share for another context
  saturated        the other-context median is below SATURATED on probabilities: the black box
                   is nearly certain there, so the ratio is large without the change being large
Per dataset: the median, smallest and largest of each over the seeds. Overall: how many datasets
have a median evidence_ratio of at least HALF, outside saturated ones.

    python -m scripts.analyze_evidence

Writes results-invariant/evidence/evidence.json and evidence_by_seed.csv; exits non-zero when a
dataset or seed is missing, or a file was made with the fingerprint column off.
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import sys

import numpy as np

import config as C

SATURATED = 1e-3
HALF = 0.5


def seed_rows(result: dict, seed: int) -> list[dict]:
    rows = []
    for did, v in result["datasets"].items():
        q = v["decided_on"]
        st = v[q]["stats"]
        other = st["other"]["median"]
        row = {"dataset_id": int(did), "seed": seed, "on": q, "doubled_abs": st["doubled"]["median"], "other_abs": other,
               "evidence_ratio": st["doubled"]["median"] / other if other > 0 else float("nan"),
               "half_ratio": st["half_doubled"]["median"] / other if other > 0 else float("nan"),
               "saturated": bool(q == "prob" and other < SATURATED)}
        if "queries_with_another_ranking" in st["doubled"]:
            n = v["n_queries"]
            row["ranking_changed"] = st["doubled"]["queries_with_another_ranking"] / n
            row["ranking_changed_other"] = st["other"]["queries_with_another_ranking"] / n
        rows.append(row)
    return rows


def summarise(rows: list[dict]) -> dict:
    out = {}
    for did in sorted({r["dataset_id"] for r in rows}):
        rs = [r for r in rows if r["dataset_id"] == did]
        s = {"seeds": sorted(r["seed"] for r in rs), "on": rs[0]["on"], "saturated": any(r["saturated"] for r in rs)}
        for k in ("evidence_ratio", "half_ratio", "doubled_abs", "other_abs", "ranking_changed", "ranking_changed_other"):
            v = np.array([r[k] for r in rs if k in r], dtype=float)
            if v.size:
                s[k] = {"median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}
        out[str(did)] = s
    usable = [s for s in out.values() if not s["saturated"]]
    return {"datasets": out, "usable": len(usable),
            "median_ratio_at_least_half": f"{sum(s['evidence_ratio']['median'] >= HALF for s in usable)}/{len(usable)}",
            "saturated_threshold": SATURATED, "half": HALF}


def analyse(results_dir: str, out_dir: str, seeds, datasets) -> dict:
    errors, rows = [], []
    for seed in seeds:
        path = os.path.join(results_dir, f"duplication_check_s{seed}.json")
        if not os.path.exists(path):
            errors.append(f"{path} does not exist"); continue
        r = json.load(open(path))
        if r.get("fingerprint") is not True or any(v.get("resolved_fingerprint") != ["True"] for v in r["datasets"].values()):
            errors.append(f"{path} was not made with TabPFN's default fingerprint column")
        missing = sorted(set(map(str, datasets)) - set(r["datasets"]))
        if missing:
            errors.append(f"{path} lacks datasets {missing}")
        rows += seed_rows(r, seed)
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    result = {"errors": errors, "seeds": list(seeds)}
    if not errors:
        result.update(summarise(rows))
        from scripts.analyze_rq1 import write_csv
        write_csv(os.path.join(out_dir, "evidence_by_seed.csv"), rows)
    with open(os.path.join(out_dir, "evidence.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    locked = [d["id"] for d in json.load(open(os.path.join(C.INVARIANT_DIR, "locked_datasets_v2.json")))["datasets"]]
    out_dir = os.path.join(C.INVARIANT_DIR, "evidence")
    r = analyse(C.RQ1_RESULTS_DIR, out_dir, C.RQ1_SEEDS, locked)
    for e in r["errors"]:
        print(f"ERROR: {e}")
    if r["errors"]:
        return 1
    for did, s in r["datasets"].items():
        e = s["evidence_ratio"]
        print(f"{did:>6} on {s['on']:<4} evidence ratio median {e['median']:.2f} [{e['min']:.2f}, {e['max']:.2f}]"
              + (" (saturated)" if s["saturated"] else ""))
    print(f"median evidence ratio >= {HALF}: {r['median_ratio_at_least_half']} usable datasets -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
