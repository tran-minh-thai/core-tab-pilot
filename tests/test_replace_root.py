"""Reading some datasets of an RQ1 analysis from another root, and the phi = 0 variant of the
approximate chunks."""
from __future__ import annotations

import numpy as np

from src import rq1 as R


def _chunk(root, did, seed, cond, idx_tag, queries=(1, 2)):
    recs = [{"record": "context", "m": m, "index_sha256": f"{idx_tag}{m}", "baseline": [0.0, 1.0]} for m in range(2)]
    R.write_chunk(str(root), did, seed, cond, recs, {"query_test_index": list(queries)})


def test_chunk_root_and_context_check(tmp_path):
    from scripts.analyze_rq1 import chunk_root, same_contexts
    base, new = tmp_path / "base", tmp_path / "new"
    for root in (base, new):
        _chunk(root, 31, 11, "size-0.50", "a")
    _chunk(base, 31, 11, "explainer", "a")
    rep = {31: str(new)}
    assert chunk_root(str(base), rep, 31, "size-0.50") == str(new)
    assert chunk_root(str(base), rep, 31, "explainer") == str(base)      # an exact root has no explainer chunk
    assert chunk_root(str(base), rep, 15, "size-0.50") == str(base)
    assert chunk_root(str(base), None, 31, "size-0.50") == str(base)
    _chunk(new, 31, 11, "explainer", "a")
    assert chunk_root(str(base), rep, 31, "explainer") == str(new)       # a phi = 0 root has one
    assert same_contexts(str(base), str(new), 31, 11, "size-0.50")
    _chunk(new, 31, 11, "size-0.50", "b")                                  # injected: other contexts
    assert not same_contexts(str(base), str(new), 31, 11, "size-0.50")
    _chunk(new, 31, 11, "size-0.50", "a", queries=(1, 3))                   # injected: other queries
    assert not same_contexts(str(base), str(new), 31, 11, "size-0.50")


def test_phi0_zeroes_exact_equality_only():
    from scripts.phi0_variant import zero_mask
    base = np.array([0.5, 2.0, 1.0])
    Q = np.array([[0.5, 2.0 + 1e-13, 3.0], [0.0, 2.0, 1.0]])
    assert zero_mask(base, Q).tolist() == [[True, False, False], [False, True, True]]


def test_h5_only_where_reference_explanations_are_approximate():
    from src.rq1_hypotheses import evaluate
    rows = []
    for d, sh in ((1, "approximate"), (2, "exact-active"), (3, "approximate-phi0")):
        for c in ("size-0.25", "size-0.50", "size-0.80", "ratio-0.50x", "ratio-0.25x"):
            for s in (11, 22):
                rows.append({"dataset_id": d, "seed": s, "condition": c, "shapley": sh, "instability": 0.2,
                             "rho_bar": 0.6, "kendall_distance": 0.2, "W": 0.8, "share_model": 0.7})
        rows.append({"dataset_id": d, "seed": 11, "condition": "explainer", "shapley": "approximate",
                     "rho_bar_explainer": 0.9})
    res = evaluate(rows, ["size-0.25", "size-0.50", "size-0.80"], (0.25, 0.5, 0.8),
                   ["ratio-0.50x", "ratio-0.25x"], "size-0.50", bootstrap="bootstrap-1.00", explainer="explainer")
    assert sorted(res["H5"]["datasets"]) == ["1", "3"]
    assert res["H3"]["n_cells"] == 0 and sorted(res["H3"]["descriptive_exact_active"]) == ["2/11", "2/22"]
