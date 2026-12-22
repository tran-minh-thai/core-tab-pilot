"""
Analyse the chunks of an RQ1 root: integrity checks first, then per-query measures and a summary
per (dataset, condition). The measures are derived from deterministic artifacts and depend on no
machine, so they are written to the machine-independent tree, never back into results/.

    python -m scripts.analyze_rq1 --probe       # the probe root (the signal round)
    python -m scripts.analyze_rq1               # the campaign root in results/

Writes results-invariant/rq1_analysis/<tree>_<root name>/: per_query.csv, summary.csv,
discordance_by_pair.csv, hypotheses.json (the registered hypotheses, see src/rq1_hypotheses.py)
and integrity.json (every chunk read, every check with its count, and the code of the analysis).
Exits non-zero, after writing integrity.json, if a chunk is missing, broken or inconsistent.
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import os
import shutil
import sys
from pathlib import Path

import config as C
from src import rq1 as R
from src.rq1_analysis import ChunkError, chunk_discordance, chunk_rows, read_chunk, summarise
from src.rq1_hypotheses import evaluate

FIRST = ["dataset_id", "seed", "condition", "kind", "shapley", "d", "query", "M_used"]


def chunk_root(root: str, replace: dict | None, did: int, cond: str) -> str:
    """The root a chunk is read from: the replacement root for a replaced dataset. The explainer-noise
    condition comes from the base root unless the replacement root has it too (an exact root has none:
    there is no explainer noise to measure)."""
    if replace and did in replace:
        if cond != "explainer" or glob.glob(os.path.join(replace[did], str(did), "seed*", "explainer.done.json")):
            return replace[did]
    return root


def same_contexts(root_a: str, root_b: str, did: int, seed: int, cond: str) -> bool:
    """Whether two chunks drew the same context rows (index_sha256 of every context, in order) for the
    same queries."""
    def ctx(root):
        meta, recs = read_chunk(root, did, seed, cond)
        return meta["query_test_index"], [r["index_sha256"] for r in recs if r["record"] == "context"]
    return ctx(root_a) == ctx(root_b)


def discover(root: str) -> list[tuple[int, int, str]]:
    found = []
    for p in glob.glob(os.path.join(root, "*", "seed*", "*.done.json")):
        parts = Path(p).parts
        found.append((int(parts[-3]), int(parts[-2].removeprefix("seed")), parts[-1].removesuffix(".done.json")))
    return sorted(found)


def expected_conditions(did: int, d: int) -> list[str]:
    return [c.name for c in R.plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS,
                                             exact=d <= C.RQ1_EXACT_MAX_D,
                                             bootstrap=did in C.RQ1_BOOTSTRAP_DATASETS)]


def write_csv(path: str, rows: list[dict]) -> None:
    keys = FIRST + sorted({k for r in rows for k in r} - set(FIRST))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in keys if any(k in r for r in rows)], extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()})


def hypotheses(rows: list[dict]) -> dict:
    """The registered hypotheses, with the condition names taken from the configured plan."""
    conds = R.plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS, exact=False,
                              bootstrap=True)
    sizes = sorted((c for c in conds if c.kind == "size"), key=lambda c: c.frac)
    ratios = sorted((c for c in conds if c.kind == "ratio"), key=lambda c: -c.scale)
    boot = next(c.name for c in conds if c.kind == "bootstrap")
    expl = next(c.name for c in conds if c.kind == "explainer")
    return evaluate(rows, [c.name for c in sizes], tuple(c.frac for c in sizes), [c.name for c in ratios],
                    R.reference_name(C.RQ1_REFERENCE_SIZE), bootstrap=boot, explainer=expl)


def analyse(root: str, out_dir: str, only: list[str] | None = None, replace: dict | None = None) -> dict:
    """only: a subset of conditions the root was run for (a filtered plan); then just those are
    required, and the registered hypotheses, which need the full plan, are not evaluated.
    replace: {dataset: root} read those datasets' chunks (all but the explainer condition) from
    another root, after checking that each one drew the same contexts and queries as the base root."""
    if not os.path.isdir(root):
        raise SystemExit(f"{root} does not exist")
    chunks = discover(root)
    if not chunks:
        raise SystemExit(f"{root} exists but holds no finished chunk (no *.done.json)")
    if os.path.exists(out_dir):
        shutil.rmtree(out_dir)                     # never leave a previous analysis looking current
    os.makedirs(out_dir)
    rows, discordance, chunk_errors, plan_errors, code_hashes = [], [], [], [], set()
    typing_checked = decomposition_checked = 0
    seen = {}
    replaced = 0
    for did, seed, cond in chunks:
        src = chunk_root(root, replace, did, cond)
        try:
            if src != root:
                if not same_contexts(root, src, did, seed, cond):
                    raise ChunkError(f"{src}: {did}/seed{seed}/{cond} drew other contexts or queries than {root}")
                replaced += 1
            meta, records = read_chunk(src, did, seed, cond)
            got = chunk_rows(meta, records)
            pairs = chunk_discordance(meta, records)
        except ChunkError as e:
            chunk_errors.append(str(e))
            continue
        rows += got
        discordance += pairs
        seen.setdefault((did, seed), (meta["d"], set()))[1].add(cond)
        code_hashes.add(meta["code_sha256"])
        typing_checked += sum(1 for r in records if r["record"] == "context" and r.get("model_categorical") is not None)
        decomposition_checked += sum(1 for r in records if r["record"] == "cross")
    for (did, seed), (d, conds) in sorted(seen.items()):
        wanted = [c for c in expected_conditions(did, d) if not only or c in only]
        missing = [c for c in wanted if c not in conds]
        extra = sorted(conds - set(wanted))
        if only and extra:
            plan_errors.append(f"dataset {did} seed {seed}: conditions {extra} are outside --conditions")
        if missing:
            plan_errors.append(f"dataset {did} seed {seed}: conditions {missing} have no finished chunk")
    errors = chunk_errors + plan_errors
    from tools.run_manifest import code_hash, git_state
    integrity = {"root": Path(root).as_posix(), "conditions": only or "full plan", "chunks_found": len(chunks),
        "chunks_used": len(chunks) - len(chunk_errors), "rows": len(rows),
        "replaced": {str(k): Path(v).as_posix() for k, v in (replace or {}).items()},
        "chunks_replaced_with_equal_contexts": replaced,
        "contexts_with_typing_checked": typing_checked, "decomposition_terms_checked": decomposition_checked,
        "chunk_code_sha256": sorted(code_hashes), "errors": errors,
        "analysis": {"code_sha256": code_hash()["code_sha256"], "commit": git_state()["commit"]}}
    with open(os.path.join(out_dir, "integrity.json"), "w") as f:
        json.dump(integrity, f, indent=2)
    if not errors:
        write_csv(os.path.join(out_dir, "per_query.csv"), rows)
        write_csv(os.path.join(out_dir, "summary.csv"), summarise(rows))
        write_csv(os.path.join(out_dir, "discordance_by_pair.csv"), discordance)
        if not only:
            with open(os.path.join(out_dir, "hypotheses.json"), "w") as f:
                json.dump(hypotheses(rows), f, indent=2)
    return integrity


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", action="store_true", help=f"analyse the probe root in {C.RESULTS_DIR}/")
    ap.add_argument("--root", default=None, help="an RQ1 root to analyse instead of the configured one")
    ap.add_argument("--conditions", nargs="*", default=None,
                    help="the conditions a filtered root was run for; no hypotheses are evaluated then")
    ap.add_argument("--replace-root", default=None,
                    help="read the datasets of --replace from this root (all conditions but the explainer one)")
    ap.add_argument("--replace", type=int, nargs="*", default=None, help="dataset ids read from --replace-root")
    ap.add_argument("--name", default=None, help="name of the output directory (default: <tree>_<root name>)")
    args = ap.parse_args(argv)
    if bool(args.replace_root) != bool(args.replace):
        raise SystemExit("--replace-root and --replace go together")
    replace = {d: args.replace_root for d in args.replace} if args.replace else None
    from scripts.run_rq1 import root_dir
    root = args.root or root_dir(C.RQ1_M, C.RQ1_N_QUERIES, "tabpfn", probe=args.probe)
    tree = Path(root).parts[0]
    out_dir = os.path.join(C.INVARIANT_DIR, "rq1_analysis", args.name or f"{tree}_{Path(root).name}")
    if replace and not args.name:
        raise SystemExit("an analysis that replaces datasets needs --name, so it never overwrites the base analysis")
    print(f"analysing {Path(root).as_posix()} -> {Path(out_dir).as_posix()}")
    integrity = analyse(root, out_dir, args.conditions, replace)
    print(f"{integrity['chunks_found']} chunks, {integrity['rows']} query rows, typing checked in "
          f"{integrity['contexts_with_typing_checked']} contexts, {integrity['decomposition_terms_checked']} "
          f"decomposition terms checked")
    for e in integrity["errors"]:
        print(f"ERROR: {e}")
    return 1 if integrity["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
