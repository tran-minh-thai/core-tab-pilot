"""
Where the baseline part of the decomposition comes from: the replacement value of a categorical feature
is its mode in the context, and a mode that is nearly tied switches between contexts, which changes the
game by a whole category at once; the mean of a numeric feature only moves a little.

For every run of the reference size with cross terms (dataset, seed), the contexts 1..M-1 are split by
whether the mode of any categorical feature differs from that of context 0, and the model share is
computed in both groups as sum |model part|^2 / sum (|model part|^2 + |baseline part|^2). Descriptive,
written after the model share of the added datasets was seen; H3 keeps its registered rule, which is the
mean of the per-query shares (also written here as share_registered).

    python -m scripts.baseline_switch
Writes results-invariant/baseline_switch/summary.json.
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

import config as C
from scripts.phi0_variant import DATASETS as ADDED
from src.rq1 import decompose, reference_name
from src.rq1_analysis import _context_explanations, _where, read_chunk

BASE = "results/rq1_M10_nq30"
EXACT = "results/rq1_M10_nq30_exact"
OUT = "results-invariant/baseline_switch"
ALL = (15, 37, 1480, 1464, *ADDED)


def switch_shares(phi, m0, zm, baselines, categorical) -> dict:
    """phi, m0, zm: (M, Q, d) explanations, f_m under baseline 0, f_0 under baseline m (index 0 unused)."""
    model, base = decompose(phi[0], phi[1:], m0[1:], zm[1:])
    ms, bs = (model ** 2).sum(-1), (base ** 2).sum(-1)                       # (M-1, Q)
    cat = list(categorical)
    sw = baselines[1:][:, cat] != baselines[0, cat][None]                    # (M-1, len(cat))
    any_sw = sw.any(axis=1)

    def share(idx):
        return float(ms[idx].sum() / (ms[idx].sum() + bs[idx].sum())) if idx.any() else None
    return {"share_registered": float(np.mean(ms.sum(0) / (ms.sum(0) + bs.sum(0)))),
            "contexts_same_mode": int((~any_sw).sum()), "share_same_mode": share(~any_sw),
            "contexts_switched": int(any_sw.sum()), "share_switched": share(any_sw),
            "switched_features": {str(cat[j]): int(sw[:, j].sum()) for j in range(len(cat)) if sw[:, j].any()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    from tools.run_manifest import code_hash, git_state
    runs = {}
    for did in ALL:
        root = EXACT if did in ADDED else BASE
        for seed in C.RQ1_SEEDS:
            meta, rec = read_chunk(root, did, seed, reference_name(C.RQ1_REFERENCE_SIZE))
            phi, _ = _context_explanations(meta, rec, _where(meta))
            m0, zm = np.full(phi.shape, np.nan), np.full(phi.shape, np.nan)
            for r in rec:
                if r["record"] == "cross":
                    m0[r["m"], r["query"]] = r["phi_m_base0"]; zm[r["m"], r["query"]] = r["phi_0_basem"]
            if np.isnan(m0[1:]).any() or np.isnan(zm[1:]).any():
                raise SystemExit(f"{_where(meta)}: a cross term is missing")
            B = np.array([r["baseline"] for r in sorted((r for r in rec if r["record"] == "context"), key=lambda r: r["m"])])
            runs[f"{did}/{seed}"] = {"dataset_id": did, "seed": seed, **switch_shares(phi, m0, zm, B, meta["categorical"])}
    same = [v["share_same_mode"] for v in runs.values() if v["share_same_mode"] is not None]
    added = {k: v for k, v in runs.items() if v["dataset_id"] in ADDED}
    old = {k: v for k, v in runs.items() if k not in added}
    summary = {"runs": runs,
               "added": {"runs": len(added), "below_half": sum(v["share_registered"] <= 0.5 for v in added.values()),
                         "min_same_mode": min(v["share_same_mode"] for v in added.values()),
                         "runs_with_switch": sum(v["contexts_switched"] > 0 for v in added.values()),
                         "contexts_switched": sum(v["contexts_switched"] for v in added.values()),
                         "contexts": sum(v["contexts_switched"] + v["contexts_same_mode"] for v in added.values())},
               "registered": {"runs": len(old), "contexts_switched": sum(v["contexts_switched"] for v in old.values())},
               "analysis": {**code_hash(), "commit": git_state()["commit"]}}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w", newline="\n") as f:
        json.dump(summary, f, indent=1)
    print(summary["added"], summary["registered"], "min same-mode share over all runs", round(min(same), 3))
    return 0


if __name__ == "__main__":
    sys.exit(main())
