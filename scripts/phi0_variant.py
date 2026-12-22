"""
The stored approximate Shapley values with the value of every null player set to exactly 0.

A feature whose query value equals its baseline value never changes the model input, so its exact
Shapley value is 0 (scripts/exact_active_check, src.rq1._exact_phi_active); OddSHAP returns a small
nonzero value there. This writes a copy of the approximately explained datasets' chunks of an RQ1 root
in which those values, and only those, are 0: the context and explainer chunks of every seed. The
query values come from the table and split of the campaign (the same loader), the baselines from the
stored context records, and the comparison is exact equality.

    python -m scripts.phi0_variant            # results/rq1_M10_nq30 -> results-invariant/rq1_phi0/...

The output is a derived artifact (no model call), so it is written to the machine-independent tree. Its
chunks keep their records; the explanation and explainer records gain "phi_zeroed" (the number of values
set to 0), and the meta of each chunk "shapley": "approximate-phi0" and "source_jsonl_sha256".
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

import config as C
from src import rq1 as R

DATASETS = (29, 31, 46938)


def zero_mask(base, Q) -> np.ndarray:
    """(n_queries, d) True where the query value equals the baseline value."""
    return np.asarray(Q, dtype=float) == np.asarray(base, dtype=float)[None, :]


def _reference_context0(src_root, did, seed) -> dict:
    """The context record of context 0 at the reference size (it holds the baseline)."""
    ref = R.reference_name(C.RQ1_REFERENCE_SIZE)
    for line in open(R.chunk_paths(src_root, did, seed, ref)[0]):
        r = json.loads(line)
        if r["record"] == "context" and r["m"] == 0:
            return r
    raise SystemExit(f"no context 0 in {did}/seed{seed}/{ref}")


def convert_chunk(src_root, out_root, did, seed, cond, Q) -> dict:
    data_path, done_path = R.chunk_paths(src_root, did, seed, cond)
    meta = json.load(open(done_path))
    if R._file_sha256(data_path) != meta["jsonl_sha256"]:
        raise SystemExit(f"{data_path} does not match its .done.json")
    recs = [json.loads(line) for line in open(data_path)]
    ctx = {r["m"]: r for r in recs if r["record"] == "context"}
    if meta["kind"] == "explainer":
        # the explainer runs explain the first context of the reference size; its record holds no
        # baseline, so take it from that chunk, after checking that the rows are the same
        ref0 = _reference_context0(src_root, did, seed)
        if ctx[0]["index_sha256"] != ref0["index_sha256"]:
            raise SystemExit(f"{did}/seed{seed}: the explainer context is not context 0 of the reference size")
        bases = {0: ref0["baseline"]}
    else:
        bases = {m: r["baseline"] for m, r in ctx.items()}
    zeroed = cells = 0
    for r in recs:
        if r["record"] == "explanation":
            mask = zero_mask(bases[r["m"]], Q[r["query"]][None, :])[0]
        elif r["record"] == "explainer":                    # explained under context 0 of the reference size
            mask = zero_mask(bases[0], Q[r["query"]][None, :])[0]
        else:
            continue
        r["phi"] = [0.0 if z else v for v, z in zip(r["phi"], mask)]
        r["phi_zeroed"] = int(mask.sum())
        zeroed += int(mask.sum()); cells += len(mask)
    out_meta = {k: v for k, v in meta.items() if k not in ("records", "jsonl_sha256")}
    out_meta |= {"shapley": "approximate-phi0", "source_jsonl_sha256": meta["jsonl_sha256"],
                 "source_root": src_root}
    R.write_chunk(out_root, did, seed, cond, recs, out_meta)
    return {"zeroed": zeroed, "cells": cells}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=f"{C.RQ1_RESULTS_DIR}/rq1_M{C.RQ1_M}_nq{C.RQ1_N_QUERIES}")
    ap.add_argument("--out", default=f"{C.INVARIANT_DIR}/rq1_phi0/rq1_M{C.RQ1_M}_nq{C.RQ1_N_QUERIES}")
    args = ap.parse_args(argv)
    from scripts.run_rq1 import LOCK, make_loader
    from tools.run_manifest import write_manifest
    locked = {d["id"]: d for d in json.load(open(LOCK))["datasets"]}
    load = make_loader(locked)
    report = {}
    for did in DATASETS:
        for seed in C.RQ1_SEEDS:
            _, _, _, X_test, _ = load(did, seed)
            conds = sorted(p.removesuffix(".done.json")
                           for p in os.listdir(os.path.join(args.src, str(did), f"seed{seed}")) if p.endswith(".done.json"))
            for cond in conds:
                meta = json.load(open(R.chunk_paths(args.src, did, seed, cond)[1]))
                Q = X_test[np.asarray(meta["query_test_index"])]
                report[f"{did}/seed{seed}/{cond}"] = convert_chunk(args.src, args.out, did, seed, cond, Q)
    with open(os.path.join(args.out, "zeroed.json"), "w") as f:
        json.dump(report, f, indent=2)
    write_manifest(args.out, "phi0_variant", extra={"argv": sys.argv, "src": args.src})
    tot = sum(v["zeroed"] for v in report.values()); cells = sum(v["cells"] for v in report.values())
    print(f"{len(report)} chunks; {tot} of {cells} values set to 0 -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
