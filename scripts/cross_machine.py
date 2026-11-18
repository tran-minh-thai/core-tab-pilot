"""
Cross-machine comparison: the same RQ1 chunks computed on two machines. Descriptive, registered
before the measurement-machine runs (RQ1 registration, addendum of 2026-10-07).

A chunk is compared only when both copies have the same table, the same query indices and, for
every context m, the same context index hash; any other pair is listed as not comparable and the
tool exits non-zero, so a silent mismatch cannot pass as agreement.

Per comparable chunk, on the explanation records (exact Shapley vectors):
  machine_max      largest over (context, query) of max_features |phi_A - phi_B|
  machine_median   median over (context, query) of the same per-query difference
  other_median     median over (context pair m, m+1, query) of max_features |phi_m - phi_m+1| on
                   machine A: the change made by another context of the same design, the scale the
                   context-doubling check also uses
  max_ratio, median_ratio   machine_max / other_median, machine_median / other_median
  ranking_changed  (context, query) cells whose |phi| ranking differs between the machines, and
                   the number of cells compared
With the default roots it also compares, on the datasets of machine A, the bootstrap-versus-half-
pool verdicts and the context-doubling evidence ratios; datasets that only machine B ran are listed
as not compared, and a dataset of machine A missing on machine B makes the tool exit non-zero.

    python -m scripts.cross_machine
    python -m scripts.cross_machine --a results/rq1_M10_nq30 --b results-probe/colab-t4/rq1_M10_nq30

Writes results-invariant/cross_machine/<name of root A>/chunks.csv and summary.json.
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np

from tools.run_manifest import code_hash, git_state

DEFAULT_PAIRS = (
    ("results/rq1_M10_nq30", "results-probe/colab-t4/rq1_M10_nq30"),
    ("results/rq1_M10_nq30_nofp", "results-probe/colab-t4/rq1_M10_nq30_nofp"),
)
OUT_DIR = "results-invariant/cross_machine"
RESAMPLING = ("resampling_check_M10_nq20_s20_summary.json", "resampling_check_M10_nq20_s20_nofp_summary.json")
EVIDENCE = tuple(f"duplication_check_s{s}.json" for s in (11, 22, 33))


def chunks(root: str) -> dict:
    """{(dataset, seed, condition): path of the .jsonl} for every finished chunk under root."""
    out = {}
    for p in glob.glob(os.path.join(root, "*", "seed*", "*.done.json")):
        parts = Path(p).parts
        key = (int(parts[-3]), int(parts[-2].removeprefix("seed")), parts[-1].removesuffix(".done.json"))
        out[key] = p[: -len(".done.json")] + ".jsonl"
    return out


def read_chunk(path: str) -> tuple[dict, dict, dict]:
    """(meta from .done.json, {m: context index hash}, {(m, query): phi})."""
    meta = json.load(open(path[: -len(".jsonl")] + ".done.json", encoding="utf-8"))
    contexts, phi = {}, {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["record"] == "context":
                contexts[r["m"]] = r["index_sha256"]
            elif r["record"] == "explanation":
                phi[(r["m"], r["query"])] = np.asarray(r["phi"], dtype=float)
    return meta, contexts, phi


def mismatch(meta_a, ctx_a, phi_a, meta_b, ctx_b, phi_b) -> str | None:
    """Why two copies of a chunk cannot be compared, or None when they can."""
    for k in ("table_sha256", "query_test_index", "d"):
        if meta_a.get(k) != meta_b.get(k):
            return f"{k} differs"
    if ctx_a != ctx_b:
        return "context index hashes differ"
    if set(phi_a) != set(phi_b):
        return "different (context, query) cells"
    if not phi_a:
        return "no explanation records"
    return None


def _ranking(v: np.ndarray) -> tuple:
    return tuple(np.argsort(-np.abs(v), kind="stable"))


def compare(phi_a: dict, phi_b: dict) -> dict:
    cells = sorted(phi_a)
    diff = np.array([np.abs(phi_a[c] - phi_b[c]).max() for c in cells])
    ms = sorted({m for m, _ in cells})
    other = [np.abs(phi_a[(m, q)] - phi_a[(n, q)]).max()
             for m, n in zip(ms, ms[1:]) for (mm, q) in cells if mm == m and (n, q) in phi_a]
    other_median = float(np.median(other)) if other else float("nan")
    changed = sum(_ranking(phi_a[c]) != _ranking(phi_b[c]) for c in cells)
    return {"cells": len(cells), "other_pairs": len(other),
            "machine_max": float(diff.max()), "machine_median": float(np.median(diff)),
            "other_median": other_median,
            "max_ratio": float(diff.max()) / other_median, "median_ratio": float(np.median(diff)) / other_median,
            "ranking_changed": int(changed)}


def run_pair(root_a: str, root_b: str) -> tuple[list[dict], list[dict], dict]:
    ca, cb = chunks(root_a), chunks(root_b)
    rows, refused = [], []
    for key in sorted(set(ca) & set(cb)):
        a, b = read_chunk(ca[key]), read_chunk(cb[key])
        why = mismatch(*a, *b)
        if why:
            refused.append({"dataset_id": key[0], "seed": key[1], "condition": key[2], "reason": why})
            continue
        rows.append({"dataset_id": key[0], "seed": key[1], "condition": key[2], **compare(a[2], b[2])})
    summary = {"root_a": root_a, "root_b": root_b, "chunks_a": len(ca), "chunks_b": len(cb),
               "chunks_in_both": len(set(ca) & set(cb)), "chunks_compared": len(rows),
               "not_comparable": refused}
    if rows:
        mr = np.array([r["max_ratio"] for r in rows])
        summary.update({
            "cells_compared": int(sum(r["cells"] for r in rows)),
            "ranking_changed": int(sum(r["ranking_changed"] for r in rows)),
            "max_ratio": {"median": float(np.median(mr)), "max": float(mr.max())},
            "median_ratio": {"median": float(np.median([r["median_ratio"] for r in rows])),
                             "max": float(max(r["median_ratio"] for r in rows))},
            "machine_max_abs": float(max(r["machine_max"] for r in rows)),
        })
    return rows, refused, summary


def resampling_verdicts(dir_a: str, dir_b: str) -> list[dict]:
    """The bootstrap-versus-half-pool verdict per dataset on both machines."""
    out = []
    for name in RESAMPLING:
        a = json.load(open(os.path.join(dir_a, name), encoding="utf-8"))["datasets"]
        b = json.load(open(os.path.join(dir_b, name), encoding="utf-8"))["datasets"]
        for did in sorted(set(a) | set(b), key=int):
            ra, rb = a.get(did, {}), b.get(did, {})
            out.append({"file": name, "dataset_id": int(did),
                        "verdict_a": ra.get("verdict"), "verdict_b": rb.get("verdict"),
                        "mean_D_a": ra.get("mean_D"), "mean_D_b": rb.get("mean_D"),
                        "D_ci95_a": ra.get("D_ci95"), "D_ci95_b": rb.get("D_ci95"),
                        "same_verdict": ra.get("verdict") is not None and ra.get("verdict") == rb.get("verdict")})
    return out


def evidence_ratios(dir_a: str, dir_b: str) -> list[dict]:
    """The context-doubling ratio per (dataset, seed) on both machines, via analyze_evidence."""
    from scripts.analyze_evidence import seed_rows
    out = []
    for name in EVIDENCE:
        seed = int(name.removesuffix(".json").rsplit("_s", 1)[1])
        ra = {r["dataset_id"]: r for r in seed_rows(json.load(open(os.path.join(dir_a, name), encoding="utf-8")), seed)}
        rb = {r["dataset_id"]: r for r in seed_rows(json.load(open(os.path.join(dir_b, name), encoding="utf-8")), seed)}
        for did in sorted(set(rb) - set(ra)):
            out.append({"dataset_id": did, "seed": seed, "only_b": True})
        for did in sorted(ra):
            out.append({"dataset_id": did, "seed": seed,
                        "evidence_ratio_a": ra.get(did, {}).get("evidence_ratio"),
                        "evidence_ratio_b": rb.get(did, {}).get("evidence_ratio")})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", help="root on the measurement machine")
    ap.add_argument("--b", help="the same plan on the other machine")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args(argv)
    pairs = [(args.a, args.b)] if args.a else list(DEFAULT_PAIRS)
    status = 0
    for root_a, root_b in pairs:
        for r in (root_a, root_b):
            if not os.path.isdir(r):
                print(f"STOP: {r} does not exist"); return 2
        rows, refused, summary = run_pair(root_a, root_b)
        summary["analysis"] = {**code_hash(), "commit": git_state()["commit"]}
        out = os.path.join(args.out, Path(root_a).name)
        os.makedirs(out, exist_ok=True)
        if rows:
            with open(os.path.join(out, "chunks.csv"), "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader(); w.writerows(rows)
        with open(os.path.join(out, "summary.json"), "w", newline="\n", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1)
        print(f"{root_a} vs {root_b}: {summary['chunks_compared']}/{summary['chunks_in_both']} chunks "
              f"compared, {summary.get('cells_compared', 0)} cells, ranking changed in "
              f"{summary.get('ranking_changed', 0)}; max ratio median "
              f"{summary.get('max_ratio', {}).get('median', float('nan')):.3g}, "
              f"max {summary.get('max_ratio', {}).get('max', float('nan')):.3g} -> {out}")
        if refused or not rows:
            for r in refused:
                print(f"  not comparable: {r}")
            status = 1
    if not args.a:
        dir_a, dir_b = "results", "results-probe/colab-t4"
        rv, ev = resampling_verdicts(dir_a, dir_b), evidence_ratios(dir_a, dir_b)
        same = sum(r["same_verdict"] for r in rv)
        in_a = [r for r in ev if not r.get("only_b")]
        both = [r for r in in_a if r["evidence_ratio_b"] is not None]
        only_b = sorted({r["dataset_id"] for r in ev if r.get("only_b")})
        with open(os.path.join(args.out, "resampling_and_evidence.json"), "w", newline="\n", encoding="utf-8") as fh:
            json.dump({"dir_a": dir_a, "dir_b": dir_b, "resampling": rv, "evidence": ev,
                       "analysis": {**code_hash(), "commit": git_state()["commit"]}}, fh, indent=1)
        print(f"resampling check: same verdict in {same}/{len(rv)} (file, dataset); "
              f"evidence ratio on both machines in {len(both)}/{len(in_a)} (dataset, seed) of machine A; "
              f"datasets only on machine B, not compared: {only_b}")
        if same != len(rv) or len(both) != len(in_a):
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
