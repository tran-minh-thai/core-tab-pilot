"""
Run RQ1 chunk by chunk (dataset, seed, condition). Repeat the same command to resume: complete
chunks are skipped, and chunks made from other data or other code are refused.

    python -m scripts.run_rq1                               # every locked dataset, config levels
    python -m scripts.run_rq1 --datasets 37 1464 --max-minutes 120
    python -m scripts.run_rq1 --model sklearn               # pipeline check without TabPFN

Output under <results dir>/rq1_M<M>_nq<queries>[_<model>]/:
  <dataset>/seed<seed>/<condition>.jsonl and .done.json    records and completion marker
  run_meta_rq1_<UTC time>.json                             manifest of each invocation
  COMPLETE.json (or <marker>.json)                         written once every planned chunk is done
The levels, seeds, M and the number of queries come from config (RQ1_*); every chunk records
them, with the checksum of the dataset table and of the code that produced it.
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import sys

import config as C
from src import rq1 as R

LOCK = os.path.join(C.INVARIANT_DIR, "locked_datasets_v2.json")


def root_dir(M: int, n_queries: int, model: str, probe: bool = False, fingerprint: bool = True, tag: str = "") -> str:
    """The campaign writes into the reportable tree; a probe run, or any stand-in model, into the
    probe tree, whatever it is asked. A run without TabPFN's fingerprint column has its own root."""
    base = C.RQ1_RESULTS_DIR if (model == "tabpfn" and not probe) else C.RESULTS_DIR
    # '/' on every operating system: the root is compared with the round's result directories
    # and written into the completion file, so it must not depend on os.sep.
    return (f"{base}/rq1_M{M}_nq{n_queries}" + ("" if model == "tabpfn" else f"_{model}")
            + ("" if fingerprint else "_nofp") + (f"_{tag}" if tag else ""))


def check_measurement_gpu(gpu: str, env: dict | None = None) -> None:
    """A run into the reportable tree must be on the project's measurement machine, in its locked
    environment (config.MEASUREMENT_ENV, copied from the MEASUREMENT_MACHINE.json it wrote)."""
    locked = C.MEASUREMENT_ENV
    found = repr(gpu) if gpu else "no CUDA GPU"
    if not locked.get("gpu"):
        raise SystemExit("no measurement machine is declared yet (config.MEASUREMENT_ENV is empty: no "
                         "measurement GPU, no locked versions), so "
                         f"nothing may be written to the reportable tree; this machine has {found}. "
                         f"Pass --probe for a run that does not count (it writes to {C.RESULTS_DIR}/)")
    if gpu != locked["gpu"]:
        raise SystemExit(f"the reportable campaign runs on the measurement GPU {locked['gpu']!r}; "
                         f"this machine has {found}. Pass --probe for a run that does not count "
                         f"(it writes to {C.RESULTS_DIR}/)")
    if env is None:
        from tools.machine_info import current_env
        env = current_env()
    diffs = [f"{k} is {env.get(k)!r} here, locked {v!r}" for k, v in locked.items()
             if k != "gpu" and env.get(k) != v]
    if diffs:
        raise SystemExit("this machine differs from the locked measurement environment "
                         "(config.MEASUREMENT_ENV): " + "; ".join(diffs) + ". Install the locked "
                         "versions; a deliberate change of environment is recorded before any run")


def current_gpu() -> str:
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        return ""


def build_plan(datasets: list[dict], seeds, only=None, exact_all: bool = False) -> list:
    """exact_all: every dataset is explained exactly (the active-feature path), so no dataset has
    an explainer-noise condition."""
    plan = []
    for ds in datasets:
        conds = R.plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS,
                                  exact=exact_all or ds["d"] <= C.RQ1_EXACT_MAX_D,
                                  bootstrap=ds["id"] in C.RQ1_BOOTSTRAP_DATASETS)
        conds = [c for c in conds if not only or c.name in only]
        plan += [(ds["id"], seed, c) for seed in seeds for c in conds]
    return plan


def make_loader(locked: dict):
    from scripts.lock_datasets_v2 import table_sha256
    from src.data import frozen_categorical, load_table, split_table

    def load(did, seed):
        t = load_table(did)
        sha = table_sha256(t)
        if sha != locked[did]["table_sha256"]:
            raise SystemExit(f"dataset {did} no longer matches {LOCK} ({sha[:12]} != "
                             f"{locked[did]['table_sha256'][:12]}); check it with "
                             f"python -m scripts.lock_datasets_v2 --check")
        s = split_table(t, seed)
        # column types decided once on this training pool, then fixed for every context
        return sha, s.X_train, s.y_train, s.X_test, frozen_categorical(s.X_train, t.categorical)
    return load


def factories(model: str, fingerprint: bool = True):
    from src.explainers import ShapiqTabPFNExplainer
    if model == "tabpfn":
        from src.models import TabPFNContextModel
        model_factory = lambda cat: TabPFNContextModel(categorical_features_indices=cat or None,
                                                       fingerprint=fingerprint)
    else:
        from sklearn.linear_model import LogisticRegression
        from src.models import SklearnContextModel
        model_factory = lambda cat: SklearnContextModel(lambda: LogisticRegression(max_iter=1000))
    explainer_factory = lambda rs, cat: ShapiqTabPFNExplainer(
        method="impute", max_budget=C.SHAP_MAX_BUDGET, class_index=1, random_state=rs,
        categorical_features=cat or None)
    return model_factory, explainer_factory


def completion_marker(datasets, seeds, conditions, marker) -> str | None:
    """Name of the completion file this invocation may write. COMPLETE is reserved for the full
    plan: a partial plan that wrote it would make the round runner skip the whole campaign."""
    if marker:
        if marker == "COMPLETE" and (datasets or conditions or list(seeds) != list(C.RQ1_SEEDS)):
            raise SystemExit("the marker COMPLETE is reserved for the full plan")
        return marker
    return None if (datasets or conditions or list(seeds) != list(C.RQ1_SEEDS)) else "COMPLETE"


def write_complete(root: str, plan, name: str = "COMPLETE") -> dict:
    """COMPLETE.json: what the finished campaign was made of, read back from every chunk."""
    codes, commits = set(), set()
    for did, seed, cond in plan:
        done = json.load(open(R.chunk_paths(root, did, seed, cond.name)[1]))
        codes.add(done["code_sha256"]); commits.add(done.get("commit"))
    info = {"chunks": len(plan), "code_sha256": sorted(codes), "commits": sorted(c for c in commits if c),
            "levels": {"size": list(C.RQ1_SIZE_LEVELS), "reference": C.RQ1_REFERENCE_SIZE,
                       "ratio": list(C.RQ1_CLASS_RATIO_LEVELS)}}
    with open(os.path.join(root, f"{name}.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", help="OpenML ids (default: every locked one)")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(C.RQ1_SEEDS))
    ap.add_argument("--conditions", nargs="*", help="only these condition names, e.g. size-0.50")
    ap.add_argument("--m", type=int, default=C.RQ1_M)
    ap.add_argument("--n-queries", type=int, default=C.RQ1_N_QUERIES)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop before a new chunk after this")
    ap.add_argument("--cross-terms", choices=["all", "reference", "none"], default=C.RQ1_CROSS_TERMS,
                    help="where the baseline decomposition terms are recorded (default: config)")
    ap.add_argument("--allow-mixed-code", action="store_true")
    ap.add_argument("--model", choices=["tabpfn", "sklearn"], default="tabpfn")
    ap.add_argument("--probe", action="store_true",
                    help=f"write to {C.RESULTS_DIR}/ instead of the reportable {C.RQ1_RESULTS_DIR}/")
    ap.add_argument("--marker", default=None,
                    help="name of the completion file for a filtered plan (default: COMPLETE, full plan only)")
    ap.add_argument("--no-fingerprint", action="store_true",
                    help="turn off TabPFN's fingerprint column (a separate result root, suffix _nofp)")
    ap.add_argument("--root-tag", default="",
                    help="a separate result root with this suffix, e.g. decomp: chunks already done in the "
                         "campaign root are run again there with other settings (such as --cross-terms all)")
    ap.add_argument("--exact-active", action="store_true",
                    help="exact Shapley values for every dataset, over the coalitions of the features whose "
                         "query value differs from the baseline (the others are null players, value 0); "
                         "writes to the root with suffix _exact unless --root-tag names another")
    args = ap.parse_args(argv)
    if args.exact_active and not args.root_tag:
        args.root_tag = "exact"
    if args.exact_active and args.root_tag in ("", "decomp"):
        raise SystemExit(f"--exact-active must not write into the root tagged {args.root_tag!r}")
    if args.root_tag and not args.root_tag.replace("-", "").isalnum():
        raise SystemExit(f"--root-tag must be letters, digits or '-', got {args.root_tag!r}")
    fingerprint = not args.no_fingerprint

    from tools.run_manifest import code_hash, git_state, write_manifest
    locked = {d["id"]: d for d in json.load(open(LOCK))["datasets"]}
    ids = args.datasets or list(locked)
    unknown = [i for i in ids if i not in locked]
    if unknown:
        raise SystemExit(f"datasets {unknown} are not in {LOCK}")
    plan = build_plan([locked[i] for i in ids], args.seeds, args.conditions, exact_all=args.exact_active)
    root = root_dir(args.m, args.n_queries, args.model, args.probe, fingerprint, args.root_tag)
    reportable = args.model == "tabpfn" and not args.probe          # the same rule as root_dir
    if reportable:
        check_measurement_gpu(current_gpu())
    os.makedirs(root, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_manifest(root, f"rq1_{stamp}", extra={"argv": sys.argv, "planned_chunks": len(plan),
                                                "datasets": ids, "seeds": args.seeds,
                                                "rq1_root": root, "reportable": reportable})
    code = {"code_sha256": code_hash()["code_sha256"], "commit": git_state()["commit"],
            "inference_precision": C.TABPFN_INFERENCE_PRECISION, "tabpfn_model_version": C.TABPFN_MODEL_VERSION,
            "model": args.model, "shap_removal": "impute", "shap_max_budget": C.SHAP_MAX_BUDGET,
            "fingerprint": fingerprint, "exact_block_rows": R.EXACT_BLOCK_ROWS if args.exact_active else None}
    model_factory, explainer_factory = factories(args.model, fingerprint)
    result = R.run_plan(plan, make_loader(locked), model_factory, explainer_factory, root, args.m,
                        args.n_queries, C.RQ1_EXACT_MAX_D, code, cross_terms=args.cross_terms,
                        reference=R.reference_name(C.RQ1_REFERENCE_SIZE),
                        allow_mixed_code=args.allow_mixed_code, max_minutes=args.max_minutes,
                        exact_active=args.exact_active,
                        record_seconds=reportable)
    finished = result["already_done"] + result["ran"]
    marker = completion_marker(args.datasets, args.seeds, args.conditions, args.marker)
    if result["remaining"] == 0 and marker:
        write_complete(root, plan, marker)
        print(f"COMPLETE: {finished}/{len(plan)} chunks in {root} ({marker}.json)")
    else:
        print(f"{'INCOMPLETE' if result['remaining'] else 'PARTIAL PLAN DONE'}: {finished}/{len(plan)} "
              f"chunks in {root}" + ("; run the same command again to continue" if result["remaining"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
