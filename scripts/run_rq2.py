"""
Run RQ2 chunk by chunk (dataset, seed, context). Repeat the same command to resume: complete
chunks are skipped, and chunks made from other data or other code are refused.

    python -m scripts.run_rq2                              # every locked dataset, config settings
    python -m scripts.run_rq2 --probe --datasets 37 31 --seeds 11 --marker SIGNAL
    python -m scripts.run_rq2 --model sklearn              # pipeline check without TabPFN

Output under <results dir>/rq2_nq<queries>[_<model>]/:
  <dataset>/seed<seed>/<context>.jsonl and .done.json     records and completion marker
  run_meta_rq2_<UTC time>.json                            manifest of each invocation
  COMPLETE.json (or <marker>.json)                        written once every planned chunk is done
The contexts and queries are RQ1's (src/rq2.py); the settings come from config (RQ2_*,
NEIGHBORHOOD_FRAC, SURROGATE_*, LOCAL_NBHD_*), and every chunk records them.
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import sys
import time

import config as C
from src import rq1 as R
from src import rq2 as Q
from scripts.run_rq1 import LOCK, check_measurement_gpu, current_gpu, factories, make_loader


def root_dir(n_queries: int, model: str, probe: bool = False) -> str:
    base = C.RQ2_RESULTS_DIR if (model == "tabpfn" and not probe) else C.RESULTS_DIR
    # '/' on every operating system: the root is compared with the round's result directories
    # and written into the completion file, so it must not depend on os.sep.
    return f"{base}/rq2_nq{n_queries}" + ("" if model == "tabpfn" else f"_{model}")


def settings(n_context: int) -> dict:
    return {"n_eval": C.RQ2_N_EVAL, "neighborhood_frac": C.NEIGHBORHOOD_FRAC, "max_depth": C.SURROGATE_MAX_DEPTH,
            "top_k": C.SURROGATE_TOP_K, "perm_repeats": C.RQ2_PERM_REPEATS,
            "broad_k": Q.broad_k(n_context, C.LOCAL_NBHD_FRAC, C.LOCAL_NBHD_MIN, C.RQ2_BROAD_K_MAX),
            "lime_samples": C.RQ2_LIME_SAMPLES, "lime_features": C.RQ2_LIME_FEATURES}


def build_plan(ids, seeds, only=None) -> list:
    ctx = Q.context_names(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ2_SECOND_REFERENCE)
    return [(did, seed, c) for did in ids for seed in seeds for c in ctx if not only or c[0] in only]


def completion_marker(datasets, seeds, contexts, marker) -> str | None:
    partial = bool(datasets or contexts or list(seeds) != list(C.RQ2_SEEDS))
    if marker:
        if marker == "COMPLETE" and partial:
            raise SystemExit("the marker COMPLETE is reserved for the full plan")
        return marker
    return None if partial else "COMPLETE"


def run_plan(plan, load, model_factory, root: str, n_queries: int, code: dict, allow_mixed_code=False,
             max_minutes: float = 0.0, record_seconds: bool = False, log=print) -> dict:
    start, done, ran, cache = time.time(), 0, 0, {}
    for i, (did, seed, (name, frac, which)) in enumerate(plan):
        if (did, seed) not in cache:
            cache.clear(); cache[(did, seed)] = load(did, seed)
        sha, X_pool, y_pool, X_test, categorical = cache[(did, seed)]
        if R.chunk_status(root, did, seed, name, sha, code["code_sha256"], allow_mixed_code) == "done":
            done += 1
            continue
        if max_minutes and (time.time() - start) / 60 >= max_minutes:
            log(f"time budget of {max_minutes} min used: stopping before chunk {i + 1}/{len(plan)}")
            break
        t0 = time.time()
        X_c, y_c, idx = Q.draw_context(X_pool, y_pool, seed, did, frac, which)
        est = model_factory(categorical).fit_estimator(X_c, y_c)
        q = Q.query_index(len(X_test), n_queries, seed)
        st = settings(len(y_c))
        records = Q.run_chunk(X_c, y_c, idx, len(y_pool), X_test, q, categorical, est, seed, name, st)
        meta = {"dataset_id": did, "seed": seed, "context": name, "frac": frac, "which": which,
                "n_queries": int(len(q)), "query_test_index": [int(v) for v in q], "d": int(X_pool.shape[1]),
                "pool": int(len(y_pool)), "categorical": list(categorical or []), "settings": st,
                "methods": list(Q.METHODS), "e_digest": Q.chunk_digest(records), "table_sha256": sha, **code}
        if record_seconds:
            meta["seconds"] = round(time.time() - t0, 3)
        path = R.write_chunk(root, did, seed, name, records, meta)
        ran += 1
        log(f"[{i + 1}/{len(plan)}] {path}")
    return {"planned": len(plan), "already_done": done, "ran": ran, "remaining": len(plan) - done - ran}


def write_complete(root: str, plan, name: str = "COMPLETE") -> dict:
    codes, commits = set(), set()
    for did, seed, (ctx, _, _) in plan:
        d = json.load(open(R.chunk_paths(root, did, seed, ctx)[1]))
        codes.add(d["code_sha256"]); commits.add(d.get("commit"))
    info = {"chunks": len(plan), "code_sha256": sorted(codes), "commits": sorted(c for c in commits if c)}
    with open(os.path.join(root, f"{name}.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", help="OpenML ids (default: every locked one)")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(C.RQ2_SEEDS))
    ap.add_argument("--contexts", nargs="*", help="only these contexts, e.g. size-0.50 size-0.50b")
    ap.add_argument("--n-queries", type=int, default=C.RQ2_N_QUERIES)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop before a new chunk after this")
    ap.add_argument("--allow-mixed-code", action="store_true")
    ap.add_argument("--model", choices=["tabpfn", "sklearn"], default="tabpfn")
    ap.add_argument("--probe", action="store_true",
                    help=f"write to {C.RESULTS_DIR}/ instead of the reportable {C.RQ2_RESULTS_DIR}/")
    ap.add_argument("--marker", default=None,
                    help="name of the completion file for a filtered plan (default: COMPLETE, full plan only)")
    args = ap.parse_args(argv)

    from tools.run_manifest import code_hash, git_state, write_manifest
    locked = {d["id"]: d for d in json.load(open(LOCK))["datasets"]}
    ids = args.datasets or list(locked)
    unknown = [i for i in ids if i not in locked]
    if unknown:
        raise SystemExit(f"datasets {unknown} are not in {LOCK}")
    plan = build_plan(ids, args.seeds, args.contexts)
    root = root_dir(args.n_queries, args.model, args.probe)
    reportable = args.model == "tabpfn" and not args.probe
    if reportable:
        check_measurement_gpu(current_gpu())
    os.makedirs(root, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    write_manifest(root, f"rq2_{stamp}", extra={"argv": sys.argv, "planned_chunks": len(plan), "datasets": ids,
                                                "seeds": args.seeds, "rq2_root": root, "reportable": reportable})
    code = {"code_sha256": code_hash()["code_sha256"], "commit": git_state()["commit"],
            "inference_precision": C.TABPFN_INFERENCE_PRECISION, "tabpfn_model_version": C.TABPFN_MODEL_VERSION,
            "model": args.model}
    result = run_plan(plan, make_loader(locked), factories(args.model)[0], root, args.n_queries, code,
                      allow_mixed_code=args.allow_mixed_code, max_minutes=args.max_minutes,
                      record_seconds=reportable)
    finished = result["already_done"] + result["ran"]
    marker = completion_marker(args.datasets, args.seeds, args.contexts, args.marker)
    if result["remaining"] == 0 and marker:
        write_complete(root, plan, marker)
        print(f"COMPLETE: {finished}/{len(plan)} chunks in {root} ({marker}.json)")
    else:
        print(f"{'INCOMPLETE' if result['remaining'] else 'PARTIAL PLAN DONE'}: {finished}/{len(plan)} "
              f"chunks in {root}" + ("; run the same command again to continue" if result["remaining"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
