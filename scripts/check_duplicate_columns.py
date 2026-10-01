"""
Which locked datasets have two columns that carry the same information (missing on the same
rows; an affine copy of a numeric column, or a relabelled copy where a column is categorical)? Such a pair receives near-equal attributions, so the
order of the two in a ranking is decided by the model's asymmetry, not by the data. This is a
property of the tables and depends on no machine.

    python -m scripts.check_duplicate_columns

Writes results-invariant/duplicate_columns.json (every dataset, the number of pairs checked, the
duplicated pairs by index and name, and the checksum of each table) and its manifest.
Checks the raw tables, before the train/test split and the imputation.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import config as C

LOCK = os.path.join(C.INVARIANT_DIR, "locked_datasets_v2.json")
OUT = os.path.join(C.INVARIANT_DIR, "duplicate_columns.json")


def check(tables: list) -> list[dict]:
    from scripts.lock_datasets_v2 import table_sha256
    from src.data import duplicate_column_pairs
    out = []
    for t in tables:
        n_checked, pairs = duplicate_column_pairs(t.X, t.categorical)
        out.append({"dataset_id": t.did, "name": t.name, "d": int(t.X.shape[1]), "pairs_checked": n_checked,
                    "duplicates": [{"columns": [i, j], "names": [t.feature_names[i], t.feature_names[j]],
                                    "categorical": [i in t.categorical, j in t.categorical]} for i, j in pairs],
                    "table_sha256": table_sha256(t)})
    return out


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    from scripts.lock_datasets_v2 import table_sha256
    from src.data import load_table
    from tools.run_manifest import write_manifest
    locked = json.load(open(LOCK))["datasets"]
    write_manifest(C.INVARIANT_DIR, "duplicate_columns", extra={"lock": LOCK, "datasets": [d["id"] for d in locked]})
    tables = [load_table(d["id"]) for d in locked]
    for t, d in zip(tables, locked):
        if table_sha256(t) != d["table_sha256"]:
            raise SystemExit(f"dataset {d['id']} no longer matches {LOCK}")
    result = check(tables)
    for r in result:
        names = ", ".join("/".join(p["names"]) for p in r["duplicates"]) or "none"
        print(f"{r['dataset_id']:>6} {r['name'][:32]:<32} d={r['d']:<3} pairs checked={r['pairs_checked']:<4} "
              f"duplicated: {names}")
    n = sum(len(r["duplicates"]) for r in result)
    print(f"{n} duplicated pairs in {sum(1 for r in result if r['duplicates'])}/{len(result)} datasets, "
          f"{sum(r['pairs_checked'] for r in result)} pairs checked")
    with open(OUT, "w") as f:
        json.dump({"datasets": result}, f, indent=2)
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
