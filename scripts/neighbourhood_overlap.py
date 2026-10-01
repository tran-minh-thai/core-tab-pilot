"""
How much does the treatment of categorical columns change the neighbourhood of a local
surrogate? A property of the tables; no model is fitted.

For every locked dataset, on the first RQ1 seed: the training pool as the RQ1 runner prepares
it, the first context of the reference size, and the RQ1 queries. For each query, the
surrogate neighbourhood (the N nearest context rows, N = max(20, NEIGHBORHOOD_FRAC * |C|), as in
the original W-Araucana code) is taken under the three distances of src/neighbourhood.py, and
the Jaccard overlap of each pair of neighbourhoods is averaged over the queries. Also per
dataset: the declared categorical columns by number of levels in the pool, and for the binary
ones the largest squared contribution of one mismatch under the Euclidean distance on
standardised codes, 1 / (p (1 - p)) with p the share of one level (a mismatch counts 1 under
the mixed distance).

Writes results-invariant/neighbourhood_overlap.json and its manifest.

    python -m scripts.neighbourhood_overlap
"""
from __future__ import annotations
import argparse
import itertools
import json
import os
import sys

import numpy as np

import config as C
from src.neighbourhood import DISTANCES, nearest

OUT = os.path.join(C.INVARIANT_DIR, "neighbourhood_overlap.json")


def jaccard(a, b) -> float:
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / len(a | b) if a | b else 1.0


def level_profile(X_pool, categorical) -> dict:
    """Categorical columns by number of levels, and the largest 1/(p(1-p)) of a binary one."""
    levels, inflation = {}, []
    for j in categorical:
        vals, counts = np.unique(X_pool[:, j], return_counts=True)
        levels[int(j)] = int(len(vals))
        if len(vals) == 2:
            p = counts[0] / counts.sum()
            inflation.append(1.0 / (p * (1 - p)))
    return {"levels": levels, "binary": sum(v == 2 for v in levels.values()),
            "three_or_more": sum(v >= 3 for v in levels.values()),
            "max_binary_mismatch_sq": max(inflation) if inflation else None}


def overlap(X_c, queries, categorical, n_neighbours: int) -> dict:
    ranges = X_c.max(axis=0) - X_c.min(axis=0)
    hoods = {name: [nearest(fn(X_c, x, categorical, **({"ranges": ranges} if name == "gower" else {})),
                            n_neighbours) for x in queries]
             for name, fn in DISTANCES.items()}
    return {f"{a}_vs_{b}": float(np.mean([jaccard(p, q) for p, q in zip(hoods[a], hoods[b])]))
            for a, b in itertools.combinations(DISTANCES, 2)}


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    from scripts.run_rq1 import LOCK
    from scripts.lock_datasets_v2 import table_sha256
    from src import rq1 as R
    from src.data import load_table, split_table
    from tools.run_manifest import write_manifest
    locked = json.load(open(LOCK))["datasets"]
    seed = C.RQ1_SEEDS[0]
    write_manifest(C.INVARIANT_DIR, "neighbourhood_overlap", extra={"seed": seed, "lock": LOCK})
    ref = R.Condition(R.reference_name(C.RQ1_REFERENCE_SIZE), "size", C.RQ1_REFERENCE_SIZE)
    result = {"seed": seed, "neighbourhood_frac": C.NEIGHBORHOOD_FRAC, "datasets": {}}
    for d in locked:
        t = load_table(d["id"])
        if table_sha256(t) != d["table_sha256"]:
            raise SystemExit(f"dataset {d['id']} no longer matches {LOCK}")
        s = split_table(t, seed)
        X_c, _, _ = R.draw_contexts(s.X_train, s.y_train, ref, 1, R.condition_rng(seed, d["id"], ref.name))[0]
        q_idx = np.random.default_rng(seed).choice(len(s.X_test), size=min(C.RQ1_N_QUERIES, len(s.X_test)), replace=False)
        n_nb = max(20, int(C.NEIGHBORHOOD_FRAC * len(X_c)))
        r = {"name": d["name"], "d": int(t.X.shape[1]), "context_rows": int(len(X_c)), "neighbours": n_nb,
             "queries": int(len(q_idx)), **level_profile(s.X_train, s.categorical),
             **overlap(X_c, s.X_test[q_idx], s.categorical, n_nb)}
        result["datasets"][str(d["id"])] = r
        print(f"{d['id']:>6} {d['name'][:24]:<24} cat {len(s.categorical):>2} (2 levels {r['binary']:>2}, 3+ {r['three_or_more']:>2})"
              f"  N={n_nb:<3} Jaccard eucl-mixed {r['euclidean_vs_mixed']:.3f}  eucl-gower {r['euclidean_vs_gower']:.3f}"
              f"  mixed-gower {r['mixed_vs_gower']:.3f}")
    with open(OUT, "w") as f:
        json.dump(result, f, indent=2)
    print(f"-> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
