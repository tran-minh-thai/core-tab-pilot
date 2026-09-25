"""
Pilot B - fidelity of the W-Araucana local rule surrogate when it explains TabPFN.

Runs over the first datasets of the locked list. The control is the same surrogate with
weighting switched off.

    python -m scripts.run_pilot_b --locked results-invariant/locked_datasets.json
"""
from __future__ import annotations
import argparse, json, os, time
import numpy as np

import config as C
from src import data as D
from src.models import TabPFNContextModel
from src import pilot_core as PC
from tools.run_manifest import write_manifest


def run_one_seed(dataset_ids, seed, n_queries=None):
    """Uses the original W-Araucana implementation. With SMOTE off in Phase 0 this compares
    V2 (weighted) as the main variant against V1 (unweighted) as the control."""
    n_queries = n_queries or C.N_QUERIES
    model = TabPFNContextModel()
    per_dataset = []
    for did in dataset_ids:
        X, y = D.load_dataset(did)
        Xtr, Xte, ytr, yte = D.split_and_scale(X, y, test_size=0.3, seed=seed,
                                               standardize=C.STANDARDIZE)
        queries = PC.pick_queries(Xte, yte, n_queries, seed, mode=C.QUERY_MODE,
                                  model=model, X_pool=Xtr, y_pool=ytr)
        feat = [f"f{i}" for i in range(X.shape[1])]

        # Sweep |C|: at each context size, measure V2 (weighted) against V1 (unweighted)
        by_frac = {}
        t0 = time.time()
        for frac in C.CONTEXT_FRACTIONS:
            v2 = PC.waraucana_orig_dataset(model, Xtr, ytr, queries, feat,
                                           use_weighting=True, use_smote=C.USE_SMOTE, seed=seed, frac=frac)
            v1 = PC.waraucana_orig_dataset(model, Xtr, ytr, queries, feat,
                                           use_weighting=False, use_smote=C.USE_SMOTE, seed=seed, frac=frac)
            by_frac[f"{frac:.2f}"] = {"V2_weighted": v2, "V1_unweighted": v1}
        wa_time = (time.time() - t0) / max(1, len(queries) * len(C.CONTEXT_FRACTIONS))

        full = by_frac["1.00"]["V2_weighted"]
        per_dataset.append({
            "dataset_id": int(did),
            "by_frac": by_frac,                       # fidelity, complexity and counts by |C|
            "fidelity": full["fidelity"],             # gate G0-B, at |C| = 100%; NaN if none usable
            "n_queries": full["n_queries"],           # denominator of that median ...
            "n_degenerate": full["n_degenerate"],     # ... and the single-class neighbourhoods excluded
            "sec_per_query": wa_time,
        })
    return per_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locked", required=True)
    ap.add_argument("--out", default=None, help="output directory (default: chosen by PRESET)")
    ap.add_argument("--n-queries", type=int, default=None, help="OVERRIDE Nq (validation only)")
    ap.add_argument("--seeds", default=None, help="OVERRIDE seeds, e.g. '11' or '11,22'")
    ap.add_argument("--max-datasets", type=int, default=None, help="OVERRIDE dataset count")
    # --- ablation flags, isolating one component of the weighting mechanism at a time ---
    ap.add_argument("--weight-scope", choices=["local", "global"], default=None,
                    help="ABLATION: compute the weights on a local or a global neighbourhood")
    ap.add_argument("--label-source", choices=["model", "ground_truth"], default=None,
                    help="ABLATION: score permutation importance against model predictions "
                         "or against the true labels")
    ap.add_argument("--no-standardize", action="store_true", help="ABLATION: disable StandardScaler")
    ap.add_argument("--tag", default="", help="suffix for the output filename, so ablation runs "
                                              "do not overwrite the main one")
    args = ap.parse_args()
    out_dir = args.out or C.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    if args.weight_scope:  C.WEIGHT_SCOPE = args.weight_scope
    if args.label_source:  C.WA_LABEL_SOURCE = args.label_source
    if args.no_standardize: C.STANDARDIZE = False
    print(f"[cfg] scope={C.WEIGHT_SCOPE} label={C.WA_LABEL_SOURCE} standardize={C.STANDARDIZE} "
          f"frac={C.LOCAL_NBHD_FRAC} min={C.LOCAL_NBHD_MIN}")

    n_ds = args.max_datasets or C.N_DATASETS_PILOT_B
    dataset_ids = D.load_locked(args.locked)[:n_ds]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else C.SEEDS
    if args.n_queries or args.max_datasets:   # --seeds alone is just running seed by seed
        print("[!] VALIDATION run: scope reduced below the configuration. Not a reportable run.")

    # Written after the ablation overrides, so the recorded config is the one that runs.
    write_manifest(out_dir, f"pilot_b{args.tag}_{'-'.join(map(str, seeds))}",
                   data_files=[args.locked],
                   extra={"tag": args.tag, "dataset_ids": dataset_ids,
                          "n_queries_override": args.n_queries,
                          "model": TabPFNContextModel().describe()})

    for seed in seeds:
        res = run_one_seed(dataset_ids, seed, n_queries=args.n_queries)
        with open(os.path.join(out_dir, f"pilot_b{args.tag}_{seed}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"[seed {seed}] finished {len(res)} dataset(s) -> {out_dir}")
    print("Pilot B done. Next: python -m scripts.evaluate_gate")


if __name__ == "__main__":
    main()
