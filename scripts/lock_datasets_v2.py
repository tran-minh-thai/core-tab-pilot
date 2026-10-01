"""
Freeze the Phase 1 dataset list with the properties measured on the loaded data. RUN ONCE.
Writes results-invariant/locked_datasets_v2.json and refuses to overwrite it; a change of the
list must be recorded with its reason before the file is removed and written again.

Selection rule: the binary classification datasets of OpenML-CC18 and TabArena v0.1 whose
domain is biomedical or credit; of two content duplicates the CC18 copy is kept (diabetes and
blood-transfusion also appear in TabArena as 46921 and 46913); sick was added afterwards by the
supervisor. The domain of each dataset was assigned by reading its OpenML description.

    python -m scripts.lock_datasets_v2
    python -m scripts.lock_datasets_v2 --check     # reload and compare with the locked file
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys

import numpy as np

import config as C

DATASETS_V2 = [                       # (OpenML id, suite, domain)
    (15, "OpenML-CC18", "biomedical"),
    (37, "OpenML-CC18", "biomedical"),
    (1480, "OpenML-CC18", "biomedical"),
    (1464, "OpenML-CC18", "biomedical"),
    (1510, "OpenML-CC18", "biomedical"),
    (38, "OpenML-CC18", "biomedical"),
    (29, "OpenML-CC18", "credit"),
    (31, "OpenML-CC18", "credit"),
    (46938, "TabArena-v0.1", "credit"),
]
RULE = ("binary OpenML-CC18 and TabArena v0.1 datasets in the biomedical or credit domain; the CC18 "
        "copy of a content duplicate is kept (TabArena 46921 = diabetes, 46913 = blood-transfusion); "
        "sick (38) added by the supervisor on 2026-09-25; when a table is built, columns that are all "
        "missing, constant, or an exact copy of an earlier column (added 2026-10-01) are dropped")
EXACT_SHAPLEY_MAX_D = 13              # 2^13 coalitions per query is still one batched call


def table_sha256(t) -> str:
    """Checksum of the loaded table as the pipeline sees it (codes, NaN, labels, column names)."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(t.X).tobytes())
    h.update(np.ascontiguousarray(t.y).tobytes())
    h.update(json.dumps([t.feature_names, t.categorical, t.categories, t.positive_label]).encode())
    return h.hexdigest()


def describe(did: int, suite: str, domain: str) -> dict:
    import openml
    from src.data import load_table
    t = load_table(did)
    ds = openml.datasets.get_dataset(did)
    n, d = t.X.shape
    counts = np.bincount(t.y, minlength=2)
    return {
        "id": did, "name": t.name, "suite": suite, "domain": domain,
        "openml_version": int(ds.version), "openml_md5": ds.md5_checksum,
        "n": int(n), "d": int(d), "dropped": t.dropped,
        "categorical": [t.feature_names[j] for j in t.categorical],
        "missing_cells": int(np.isnan(t.X).sum()),
        "rows_with_missing": int(np.isnan(t.X).any(axis=1).sum()),
        "duplicate_rows": int(n - len(np.unique(np.nan_to_num(t.X, nan=-9e99), axis=0))),
        "positive_label": t.positive_label, "positives": int(counts[1]),
        "minority": int(counts.min()),
        "shapley": "exact" if d <= EXACT_SHAPLEY_MAX_D else "approximate",
        "table_sha256": table_sha256(t),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="compare the data with the locked file")
    args = ap.parse_args(argv)
    out = os.path.join(C.INVARIANT_DIR, "locked_datasets_v2.json")
    if args.check:
        locked = {r["id"]: r for r in json.load(open(out))["datasets"]}
        bad = []
        for did, suite, domain in DATASETS_V2:
            now = describe(did, suite, domain)
            if now != locked.get(did):
                bad.append(f"{did} {now['name']}")
            print(f"{did:>6} {now['name']:<34} {'same' if now == locked.get(did) else 'DIFFERENT'}")
        print(f"{len(DATASETS_V2) - len(bad)}/{len(DATASETS_V2)} datasets identical to {out}")
        return 1 if bad else 0
    if os.path.exists(out):
        print(f"{out} already exists - not overwriting the locked list (use --check to compare).")
        return 1
    rows = [describe(*spec) for spec in DATASETS_V2]
    os.makedirs(C.INVARIANT_DIR, exist_ok=True)
    with open(out, "w") as f:
        json.dump({"rule": RULE, "datasets": rows}, f, indent=2)
        f.write("\n")
    for r in rows:
        print(f"{r['id']:>6} {r['name']:<34} n={r['n']:<5} d={r['d']:<3} cat={len(r['categorical']):<3}"
              f"missing={r['missing_cells']:<5} dropped={list(r['dropped'])} shapley={r['shapley']}")
    print(f"locked {len(rows)} datasets -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
