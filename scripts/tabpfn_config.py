"""
Record the inference configuration TabPFN resolves for a fit: for v3.5 it is stored in the
checkpoint, not in the package, so it can only be read from a fitted estimator. Fits the pinned
TabPFN on a small synthetic table twice, with the default configuration and with the fingerprint
column turned off, and writes every resolved field of both.

    python -m scripts.tabpfn_config

Writes <results dir>/tabpfn_resolved_config.json and its manifest.
"""
from __future__ import annotations
import argparse
import dataclasses
import json
import os
import sys

import numpy as np

import config as C


def resolved_config(est) -> dict:
    """Every field of a fitted estimator's resolved inference config, as JSON-safe values."""
    cfg = est.inference_config_
    fields = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else dict(vars(cfg))
    return json.loads(json.dumps(fields, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--reportable", action="store_true",
                    help=f"write to {C.RQ1_RESULTS_DIR}/ instead of {C.RESULTS_DIR}/, on the measurement GPU only")
    args = ap.parse_args(argv)
    out_dir = C.RQ1_RESULTS_DIR if args.reportable else C.RESULTS_DIR
    if args.reportable:
        from scripts.run_rq1 import check_measurement_gpu, current_gpu
        check_measurement_gpu(current_gpu())
    from sklearn.datasets import make_classification
    from src.models import TabPFNContextModel
    from tools.run_manifest import write_manifest
    write_manifest(out_dir, "tabpfn_config")
    X, y = make_classification(n_samples=120, n_features=5, n_informative=3, n_redundant=0, random_state=0)
    out = {}
    for name, fp in (("default", True), ("no_fingerprint", False)):
        est = TabPFNContextModel(fingerprint=fp).fit_estimator(X, y)
        out[name] = resolved_config(est)
        print(f"{name}: FINGERPRINT_FEATURE={out[name].get('FINGERPRINT_FEATURE')} "
              f"ENABLE_GPU_PREPROCESSING={out[name].get('ENABLE_GPU_PREPROCESSING')}")
    differ = sorted(k for k in out["default"] if out["default"][k] != out["no_fingerprint"].get(k))
    out["fields_that_differ"] = differ
    print(f"fields that differ between the two: {differ}")
    path = os.path.join(out_dir, "tabpfn_resolved_config.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
