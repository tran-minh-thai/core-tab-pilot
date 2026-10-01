"""RQ1 analysis: measures recomputed from the records, and every integrity check able to fire."""
from __future__ import annotations
import csv
import hashlib
import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import config as C
from scripts.analyze_rq1 import analyse
from src import metrics as MT
from src import rq1 as R
from src.explainers import ShapiqTabPFNExplainer
from src.models import SklearnContextModel
from src.rq1_analysis import ChunkError, chunk_rows, read_chunk, summarise

CODE = {"code_sha256": "c0de", "commit": "abc"}


def _load(did, seed):
    X, y = make_classification(n_samples=300, n_features=4, n_informative=3, n_redundant=0, weights=[0.7],
                               random_state=did)
    return "t4b1e", X[:220], y[:220], X[220:], []


def _build(root, exact=True, did=37):
    conds = R.plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS, exact=exact,
                              bootstrap=did in C.RQ1_BOOTSTRAP_DATASETS)
    plan = [(did, 5, c) for c in conds]
    R.run_plan(plan, _load, lambda cat: SklearnContextModel(lambda: LogisticRegression(max_iter=1000)),
               lambda rs, cat: ShapiqTabPFNExplainer(method="impute", max_budget=64, class_index=1, random_state=rs),
               str(root), M=4, n_queries=5, exact_max_d=13 if exact else 3, code=CODE,
               cross_terms="reference", reference=R.reference_name(C.RQ1_REFERENCE_SIZE), log=lambda *a: None)
    return plan


def _rewrite(root, did, seed, cond, edit):
    """Edit the records of a chunk and refresh its checksum, so only the targeted check can fire."""
    data, done = R.chunk_paths(str(root), did, seed, cond)
    recs = [json.loads(l) for l in open(data)]
    edit(recs)
    with open(data, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    meta = json.load(open(done))
    meta["jsonl_sha256"] = hashlib.sha256(open(data, "rb").read()).hexdigest()
    json.dump(meta, open(done, "w"))


def test_measures_are_recomputed_from_the_records(tmp_path):
    _build(tmp_path)
    meta, recs = read_chunk(str(tmp_path), 37, 5, "size-0.50")
    rows = chunk_rows(meta, recs)
    assert len(rows) == 5 and all(r["M_used"] == 4 for r in rows)
    phi = np.array([r["phi"] for r in recs if r["record"] == "explanation" and r["query"] == 2])
    assert rows[2]["W"] == MT.kendalls_w(phi) and rows[2]["jaccard_k"] == 3          # k = min(5, d - 1)
    assert rows[2]["kendall_distance"] == MT.kendall_distance(phi)
    assert all(0 <= r["share_model"] <= 1 for r in rows)                             # reference: decomposed
    other = chunk_rows(*read_chunk(str(tmp_path), 37, 5, "size-0.25"))
    assert all("share_model" not in r for r in other)                               # no terms off-reference


def test_analysis_writes_its_files_and_denominators(tmp_path):
    plan = _build(tmp_path / "root")
    out = tmp_path / "out"
    (out).mkdir(); (out / "stale.csv").write_text("old")
    integrity = analyse(str(tmp_path / "root"), str(out))
    assert integrity["errors"] == [] and integrity["chunks_found"] == len(plan) == integrity["chunks_used"]
    assert integrity["rows"] == len(plan) * 5 and integrity["decomposition_terms_checked"] == 3 * 5
    assert not (out / "stale.csv").exists()                                         # old output removed
    summary = list(csv.DictReader(open(out / "summary.csv")))
    assert {s["condition"] for s in summary} == {c.name for _, _, c in plan}
    assert all(s["instability_n"] == "5" and s["kendall_distance_n"] == "5" for s in summary)


@pytest.mark.parametrize("cond, edit, message", [
    ("size-0.50", lambda recs: next(r for r in recs if r["record"] == "cross").update(phi_m_base0=[0.1, 0.2]),
     "decomposition record"),
    ("size-0.50", lambda recs: next(r for r in recs if r["record"] == "cross").update(phi_0_basem=[float("nan")] * 4),
     "decomposition record"),
    ("size-0.25", lambda recs: next(r for r in recs if r["record"] == "context").update(model_categorical=[1]),
     "categorical columns differ"),
    ("size-0.80", lambda recs: recs.remove(next(r for r in recs if r["record"] == "explanation")), "record counts"),
])
def test_each_integrity_check_fires(tmp_path, cond, edit, message):
    """Each edit targets one check; the checksum is refreshed so no other check fires first."""
    _build(tmp_path)
    _rewrite(tmp_path, 37, 5, cond, edit)
    with pytest.raises(ChunkError, match=message):
        chunk_rows(*read_chunk(str(tmp_path), 37, 5, cond))


def test_a_changed_file_and_a_missing_condition_are_reported(tmp_path):
    _build(tmp_path / "root")
    data, done = R.chunk_paths(str(tmp_path / "root"), 37, 5, "ratio-0.25x")
    open(data, "a").write("{}\n")                                                   # checksum no longer matches
    import os
    os.remove(R.chunk_paths(str(tmp_path / "root"), 37, 5, "bootstrap-1.00")[1])     # unfinished chunk
    integrity = analyse(str(tmp_path / "root"), str(tmp_path / "out"))
    assert any("does not match the checksum" in e for e in integrity["errors"])
    assert any("bootstrap-1.00" in e and "no finished chunk" in e for e in integrity["errors"])
    assert not (tmp_path / "out" / "summary.csv").exists()                          # no summary from a bad root


def test_same_label_rho_needs_two_contexts():
    meta = {"dataset_id": 1, "seed": 1, "condition": "size-0.50", "kind": "size", "shapley": "exact",
            "M": 3, "n_queries": 1, "d": 3, "categorical": [], "cross_terms": False}
    probs = [0.9, 0.2, 0.1]                                                          # majority 0: two contexts
    recs = [{"record": "context", "m": m, "model_categorical": None} for m in range(3)]
    recs += [{"record": "explanation", "m": m, "query": 0, "phi": [0.3, -0.1 * m, 0.05 + m], "prob": p}
             for m, p in enumerate(probs)]
    row = chunk_rows(meta, recs)[0]
    assert row["n_same_label"] == 2 and row["flip_rate"] == pytest.approx(1 / 3)
    phi = np.array([[0.3, -0.1 * m, 0.05 + m] for m in range(3)])
    assert row["rho_bar_same_label"] == MT.mean_pairwise_spearman(phi[[1, 2]])        # contexts with label 0
    recs[3]["prob"] = 0.1; recs[4]["prob"] = 0.9; recs[5]["prob"] = 0.9                # majority 1: two contexts
    assert chunk_rows(meta, recs)[0]["n_same_label"] == 2
    meta["M"] = 2; recs = [r for r in recs if r.get("m", 0) < 2]; recs[2]["prob"] = 0.9; recs[3]["prob"] = 0.1
    row = chunk_rows(meta, recs)[0]                                                  # 1 vs 1: majority rounds to 0
    assert row["n_same_label"] == 1 and np.isnan(row["rho_bar_same_label"])


def test_same_label_rho_equals_rho_when_no_label_changes(tmp_path):
    _build(tmp_path)
    rows = chunk_rows(*read_chunk(str(tmp_path), 37, 5, "size-0.80"))
    unchanged = [r for r in rows if r["n_same_label"] == r["M_used"]]
    assert unchanged and all(r["rho_bar_same_label"] == r["rho_bar"] for r in unchanged)


def test_explainer_chunk_rows(tmp_path):
    _build(tmp_path, exact=False, did=31)
    rows = chunk_rows(*read_chunk(str(tmp_path), 31, 5, "explainer"))
    assert len(rows) == 5 and all(0 <= r["W_explainer"] <= 1 for r in rows)
    s = summarise(rows)[0]
    assert s["W_explainer_n"] == 5 and "instability_n" not in s


def test_discordance_rows_split_the_chunk_total(tmp_path):
    from src.rq1_analysis import chunk_discordance
    _build(tmp_path)
    meta, recs = read_chunk(str(tmp_path), 37, 5, "size-0.25")
    rows = chunk_discordance(meta, recs)
    assert len(rows) == 4 * 3 // 2
    phi = np.zeros((4, 5, 4))
    for r in recs:
        if r["record"] == "explanation":
            phi[r["m"], r["query"]] = r["phi"]
    by_hand = sum(MT.discordance_by_pair(phi[:, q, :]) for q in range(5))
    assert all(r["discordant"] == by_hand[r["feature_i"], r["feature_j"]] for r in rows)
    assert all(r["total"] == by_hand.sum() for r in rows) and np.isclose(sum(r["share"] for r in rows), 1)
    out = tmp_path / "out"
    analyse(str(tmp_path), str(out))
    assert len(list(csv.DictReader(open(out / "discordance_by_pair.csv")))) > 0
