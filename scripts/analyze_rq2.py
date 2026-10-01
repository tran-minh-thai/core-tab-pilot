"""
Analyse the chunks of an RQ2 root: integrity checks first, then per-query measures, the fidelity
transfer from the first reference context to every other context, the correlation of V2's
weights with RQ1's |phi| on the same context, and the registered hypotheses. The measures are
derived from deterministic artifacts and depend on no machine, so they are written to the
machine-independent tree.

    python -m scripts.analyze_rq2 --probe       # the probe root (the signal round)
    python -m scripts.analyze_rq2               # the campaign root in results/

Writes results-invariant/rq2_analysis/<tree>_<root name>/: per_query.csv, transfer.csv,
summary.csv, weight_shap.csv, hypotheses.json and integrity.json. Exits non-zero, after writing
integrity.json, if a chunk is missing, broken or inconsistent. A missing RQ1 chunk only leaves
its rows out of weight_shap.csv, with the count in integrity.json.
"""
from __future__ import annotations
import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

import config as C
from src import rq1 as R
from src import rq2 as Q
from src.rq1_analysis import ChunkError, read_chunk
from src.rq2_analysis import chunk_rows, transfer_rows, weight_shap_rows
from src.rq2_hypotheses import evaluate
from scripts.analyze_rq1 import write_csv

SUMMARY_KEYS = ("fid_e", "fid_x", "fid_fit", "balanced_fid_e", "rule_length", "tree_depth", "n_internal_nodes",
                "neighbourhood_size", "lime_r2")


def discover(root: str) -> list[tuple[int, int, str]]:
    found = []
    for p in glob.glob(os.path.join(root, "*", "seed*", "*.done.json")):
        parts = Path(p).parts
        found.append((int(parts[-3]), int(parts[-2].removeprefix("seed")), parts[-1].removesuffix(".done.json")))
    return sorted(found)


def summarise(rows: list[dict]) -> list[dict]:
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset_id"], r["context"], r["method"]), []).append(r)
    out = []
    for (did, ctx, m), rs in sorted(groups.items()):
        s = {"dataset_id": did, "context": ctx, "method": m, "n_rows": len(rs),
             "explained": sum(r["explained"] for r in rs), "seeds": sorted({r["seed"] for r in rs})}
        for k in ("expanded", "exhausted", "weights_fallback"):
            if any(k in r for r in rs):
                s[f"{k}_count"] = sum(bool(r.get(k)) for r in rs)
        for k in SUMMARY_KEYS:
            v = np.array([r[k] for r in rs if k in r], dtype=float)
            if v.size:
                f = v[np.isfinite(v)]
                s[f"{k}_n"] = int(f.size)
                s[f"{k}_mean"] = float(f.mean()) if f.size else float("nan")
        out.append(s)
    return out


def analyse(root: str, out_dir: str, rq1_root: str | None = None) -> dict:
    if not os.path.isdir(root):
        raise SystemExit(f"{root} does not exist")
    chunks = discover(root)
    if not chunks:
        raise SystemExit(f"{root} exists but holds no finished chunk (no *.done.json)")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)                     # never leave a previous analysis looking current
    os.makedirs(out_dir)
    expected = [c[0] for c in Q.context_names(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ2_SECOND_REFERENCE)]
    reference = R.reference_name(C.RQ1_REFERENCE_SIZE)
    rows, transfer, wshap, errors, loaded, codes = [], [], [], [], {}, set()
    rq1_missing = 0
    for did, seed, ctx in chunks:
        try:
            meta, rec = read_chunk(root, did, seed, ctx)
            got, _ = chunk_rows(meta, rec)
        except ChunkError as e:
            errors.append(str(e)); continue
        rows += got
        loaded[(did, seed, ctx)] = (meta, rec)
        codes.add(meta["code_sha256"])
    for (did, seed) in sorted({(d, s) for d, s, _ in loaded}):
        missing = [c for c in expected if (did, seed, c) not in loaded]
        if missing:
            errors.append(f"dataset {did} seed {seed}: contexts {missing} have no finished chunk")
            continue
        mc, rc = loaded[(did, seed, reference)]
        for other in expected:
            if other == reference:
                continue
            try:
                transfer += transfer_rows(mc, rc, *loaded[(did, seed, other)])
            except ChunkError as e:
                errors.append(str(e))
        if rq1_root:
            for ctx in (c for c in expected if not c.endswith("b")):
                try:
                    m1, r1 = read_chunk(rq1_root, did, seed, ctx)
                except ChunkError:
                    rq1_missing += 1; continue
                try:
                    wshap += weight_shap_rows(*loaded[(did, seed, ctx)], m1, r1)
                except ChunkError as e:
                    errors.append(str(e))
    from tools.run_manifest import code_hash, git_state
    integrity = {"root": Path(root).as_posix(), "rq1_root": Path(rq1_root).as_posix() if rq1_root else None,
                 "chunks_found": len(chunks), "chunks_used": len(loaded), "rows": len(rows),
                 "transfer_rows": len(transfer), "identity_checked": len(transfer),
                 "weight_shap_rows": len(wshap), "rq1_chunks_missing": rq1_missing,
                 "chunk_code_sha256": sorted(codes), "errors": errors,
                 "analysis": {"code_sha256": code_hash()["code_sha256"], "commit": git_state()["commit"]}}
    with open(os.path.join(out_dir, "integrity.json"), "w") as f:
        json.dump(integrity, f, indent=2)
    if not errors:
        write_csv(os.path.join(out_dir, "per_query.csv"), rows)
        write_csv(os.path.join(out_dir, "transfer.csv"), transfer)
        write_csv(os.path.join(out_dir, "summary.csv"), summarise(rows))
        if wshap:
            write_csv(os.path.join(out_dir, "weight_shap.csv"), wshap)
        sizes = [R.reference_name(f) for f in sorted(C.RQ1_SIZE_LEVELS)]
        with open(os.path.join(out_dir, "hypotheses.json"), "w") as f:
            json.dump(evaluate(rows, transfer, sizes, reference), f, indent=2)
    return integrity


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help=f"analyse the probe root in {C.RESULTS_DIR}/")
    ap.add_argument("--root", default=None, help="an RQ2 root to analyse instead of the configured one")
    ap.add_argument("--rq1-root", default=None, help="the RQ1 root to join (default: the one of the same tree)")
    args = ap.parse_args(argv)
    from scripts.run_rq1 import root_dir as rq1_root_dir
    from scripts.run_rq2 import root_dir
    root = args.root or root_dir(C.RQ2_N_QUERIES, "tabpfn", probe=args.probe)
    rq1 = args.rq1_root or rq1_root_dir(C.RQ1_M, C.RQ1_N_QUERIES, "tabpfn", probe=args.probe)
    tree = Path(root).parts[0]
    out_dir = os.path.join(C.INVARIANT_DIR, "rq2_analysis", f"{tree}_{Path(root).name}")
    print(f"analysing {Path(root).as_posix()} (RQ1: {Path(rq1).as_posix()}) -> {Path(out_dir).as_posix()}")
    integrity = analyse(root, out_dir, rq1 if os.path.isdir(rq1) else None)
    print(f"{integrity['chunks_found']} chunks, {integrity['rows']} rows, {integrity['transfer_rows']} transfer rows "
          f"(identity checked on each), {integrity['weight_shap_rows']} weight-SHAP rows, "
          f"{integrity['rq1_chunks_missing']} RQ1 chunks missing")
    for e in integrity["errors"]:
        print(f"ERROR: {e}")
    return 1 if integrity["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
