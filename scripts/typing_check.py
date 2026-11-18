"""
Does the fitted TabPFN keep the declared column types in every context?

Left alone, TabPFN re-infers numeric columns with few distinct values as categorical, per
context. On credit-g, existing_credits has 4 values in the training pool but only 3 in part of
the quarter-size contexts. This fits TabPFN on such contexts and on contexts where it keeps 4
values, twice each: with the column typing frozen (the study's setting) and with TabPFN's own
inference, and records which columns each fit treats as categorical.

  frozen         every frozen fit treats exactly the declared columns as categorical
  discriminates  at least one fit with TabPFN's own inference differs from the declared list,
                 so the check can see the difference it is looking for

Writes <results dir>/typing_check.json and its manifest; no timings.

    python -m scripts.typing_check
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

import config as C
from src.context import resample_context

DATASET, SEED, FRAC, COLUMN, PER_KIND = 31, 11, 0.25, "existing_credits", 3


def pick_contexts(X_pool, y_pool, col: int, per_kind: int, rng) -> list:
    """per_kind contexts where the column has fewer than 4 values and per_kind where it has 4 or more."""
    few, full = [], []
    for _ in range(2000):
        X_c, y_c = resample_context(X_pool, y_pool, FRAC, rng, stratified=True, bootstrap=False)
        n = len(np.unique(X_c[:, col]))
        (few if n < 4 else full).append((n, X_c, y_c))
        if len(few) >= per_kind and len(full) >= per_kind:
            break
    return few[:per_kind] + full[:per_kind]


def run(X_pool, y_pool, declared: list, col: int, model_factory) -> dict:
    from src.models import model_categorical
    rows = []
    for n_unique, X_c, y_c in pick_contexts(X_pool, y_pool, col, PER_KIND, np.random.default_rng(SEED)):
        row = {"size": int(len(y_c)), "column_values": int(n_unique)}
        for freeze in (True, False):
            est = model_factory(declared, freeze).fit_estimator(X_c, y_c)
            row["frozen" if freeze else "inferred"] = model_categorical(est)
        rows.append(row)
    result = {"dataset_id": DATASET, "seed": SEED, "frac": FRAC, "column": COLUMN, "declared": declared,
              "contexts": rows,
              "n_few": sum(r["column_values"] < 4 for r in rows), "n_full": sum(r["column_values"] >= 4 for r in rows)}
    result["frozen"] = bool(rows) and all(r["frozen"] == declared for r in rows)
    result["discriminates"] = any(r["inferred"] != declared for r in rows)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reportable", action="store_true",
                    help=f"write to {C.RQ1_RESULTS_DIR}/ instead of {C.RESULTS_DIR}/, on the measurement GPU only")
    args = ap.parse_args(argv)
    from src.data import frozen_categorical, load_table, split_table
    from src.models import TabPFNContextModel
    from tools.run_manifest import write_manifest
    out_dir = C.RQ1_RESULTS_DIR if args.reportable else C.RESULTS_DIR
    if args.reportable:
        from scripts.run_rq1 import check_measurement_gpu, current_gpu
        check_measurement_gpu(current_gpu())
    write_manifest(out_dir, "typing_check", extra={"dataset": DATASET, "seed": SEED, "frac": FRAC})
    t = load_table(DATASET)
    s = split_table(t, SEED)
    declared = frozen_categorical(s.X_train, t.categorical)
    col = t.feature_names.index(COLUMN)
    factory = lambda cat, freeze: TabPFNContextModel(categorical_features_indices=cat, freeze_column_types=freeze)
    result = run(s.X_train, s.y_train, declared, col, factory)
    for r in result["contexts"]:
        print(f"|C|={r['size']} {COLUMN} values={r['column_values']}  frozen={r['frozen']}  inferred={r['inferred']}")
    print(f"declared {declared}; frozen typing kept: {result['frozen']}; own inference differs somewhere: "
          f"{result['discriminates']} ({result['n_few']} contexts with <4 values, {result['n_full']} with 4)")
    path = os.path.join(out_dir, "typing_check.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
