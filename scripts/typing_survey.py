"""
How often would TabPFN read a column differently from the declared typing if it were left to infer
column types per context? Left alone, TabPFN treats a numeric column with few distinct values as
categorical, and the number of distinct values depends on the rows a context happens to hold.

For every RQ1 dataset (first seed's training pool) and every context-drawing RQ1 condition
(sizes, class ratios, bootstrap where RQ1 has it), N contexts are drawn with the RQ1 samplers on
their own random stream (not the RQ1 one), TabPFN is fitted on each with column-type inference ON
and nothing declared, and the columns it treats as categorical are compared with the list the
study declares for that pool. Counts per (dataset, condition): contexts whose inferred list
differs, and which columns differ. Data-dependent counts only; no timings.

    python -m scripts.typing_survey --reportable          # N = 100 per condition, results/, measurement GPU
    python -m scripts.typing_survey --n 20 --datasets 31  # a short check, into the probe tree

Writes <results dir>/typing_survey.json and run_meta_typing_survey.json. Exits non-zero when a
fitted model does not expose its column schema (the count would be empty, not zero).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import zlib

import numpy as np

import config as C
from src import rq1 as R
from src.models import model_categorical
from tools.run_manifest import write_manifest

LOCK = os.path.join(C.INVARIANT_DIR, "locked_datasets_v2.json")
RQ1_ROOT = os.path.join(C.RQ1_RESULTS_DIR, "rq1_M10_nq30")


def rq1_datasets(root: str = RQ1_ROOT) -> list[int]:
    return sorted(int(d) for d in os.listdir(root) if d.isdigit()) if os.path.isdir(root) else []


def survey_rng(seed: int, did: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed, did, zlib.crc32(("typing-survey/" + name).encode())])


def survey_condition(cond, X_pool, y_pool, declared, n, seed, did, fit_inferred) -> dict:
    contexts = R.draw_contexts(X_pool, y_pool, cond, n, survey_rng(seed, did, cond.name))
    differ, columns = 0, {}
    for X_c, y_c, _ in contexts:
        got = fit_inferred(X_c, y_c)
        if got is None:
            raise RuntimeError(f"dataset {did}, {cond.name}: the fitted model exposes no column schema")
        diff = sorted(set(got) ^ set(declared))
        if diff:
            differ += 1
            for j in diff:
                columns[str(j)] = columns.get(str(j), 0) + 1
    return {"contexts": len(contexts), "differ": differ, "columns": columns}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100, help="contexts per (dataset, condition)")
    ap.add_argument("--datasets", type=int, nargs="*")
    ap.add_argument("--reportable", action="store_true",
                    help=f"write to {C.RQ1_RESULTS_DIR}/ instead of {C.RESULTS_DIR}/, on the measurement GPU only")
    args = ap.parse_args(argv)
    out_dir = C.RQ1_RESULTS_DIR if args.reportable else C.RESULTS_DIR
    if args.reportable:
        from scripts.run_rq1 import check_measurement_gpu, current_gpu
        check_measurement_gpu(current_gpu())
    from scripts.run_rq1 import make_loader
    from src.models import TabPFNContextModel
    locked = {d["id"]: d for d in json.load(open(LOCK))["datasets"]}
    ids = args.datasets or rq1_datasets()
    if not ids:
        print(f"STOP: no dataset given and none found in {RQ1_ROOT}"); return 1
    seed = C.RQ1_SEEDS[0]
    write_manifest(out_dir, "typing_survey", extra={"datasets": ids, "seed": seed, "n": args.n})
    load = make_loader(locked)
    model = TabPFNContextModel(categorical_features_indices=None, freeze_column_types=False)

    def fit_inferred(X, y):
        return model_categorical(model.fit_estimator(X, y))

    out = {"seed": seed, "n_per_condition": args.n, "datasets": {}}
    for did in ids:
        _, X_pool, y_pool, _, declared = load(did, seed)
        conds = [c for c in R.plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS,
                                              exact=True, bootstrap=did in C.RQ1_BOOTSTRAP_DATASETS)]
        res = {c.name: survey_condition(c, X_pool, y_pool, declared or [], args.n, seed, did, fit_inferred)
               for c in conds}
        out["datasets"][str(did)] = {"declared": list(declared or []), "conditions": res,
                                     "contexts": sum(v["contexts"] for v in res.values()),
                                     "differ": sum(v["differ"] for v in res.values())}
        print(f"{did}: {out['datasets'][str(did)]['differ']}/{out['datasets'][str(did)]['contexts']} contexts differ")
    path = os.path.join(out_dir, "typing_survey.json")
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
