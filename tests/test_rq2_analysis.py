"""RQ2 analysis: every integrity check can fire, the transfer quantities follow their definitions,
and the registered tests match scipy and the tables they come from."""
from __future__ import annotations
import hashlib
import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import config as C
import scripts.run_rq2 as RR
from scripts.analyze_rq2 import analyse
from src import rq1 as R
from src import rq2_hypotheses as H
from src.models import SklearnContextModel
from src.rq1_analysis import ChunkError, read_chunk
from src.rq2_analysis import chunk_rows, transfer_rows

FAC = lambda cat: SklearnContextModel(lambda: LogisticRegression(max_iter=500))


def _load(did, seed):
    X, y = make_classification(n_samples=330, n_features=4, n_informative=3, n_redundant=0, random_state=did + seed)
    X[:, 3] = np.round(np.clip(X[:, 3], -1, 1))
    return "t", X[:230], y[:230], X[230:], [3]


@pytest.fixture
def built(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RQ2_LIME_SAMPLES", 200); monkeypatch.setattr(C, "RQ2_N_EVAL", 8)
    conds = [c for c in R.plan_conditions(C.RQ1_SIZE_LEVELS, C.RQ1_REFERENCE_SIZE, C.RQ1_CLASS_RATIO_LEVELS, exact=True)
             if c.kind == "size"]
    R.run_plan([(31, 11, c) for c in conds], _load, FAC, None, str(tmp_path / "rq1"), M=2, n_queries=4, exact_max_d=10,
               code={"code_sha256": "c"}, cross_terms="none", log=lambda *a: None)
    RR.run_plan(RR.build_plan([31], [11]), _load, FAC, str(tmp_path / "rq2"), 4, {"code_sha256": "c"}, log=lambda *a: None)
    return tmp_path


def _rewrite(root, did, seed, ctx, edit):
    data, done = R.chunk_paths(str(root), did, seed, ctx)
    recs = [json.loads(l) for l in open(data)]
    edit(recs)
    with open(data, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    meta = json.load(open(done))
    meta["jsonl_sha256"] = hashlib.sha256(open(data, "rb").read()).hexdigest()
    kinds = {}
    for r in recs:
        kinds[r["record"]] = kinds.get(r["record"], 0) + 1
    meta["records"] = kinds
    json.dump(meta, open(done, "w"))


def test_end_to_end_counts(built):
    i = analyse(str(built / "rq2"), str(built / "out"), str(built / "rq1"))
    assert i["errors"] == [] and i["chunks_found"] == 4 and i["rows"] == 4 * 4 * 3
    assert i["transfer_rows"] == 3 * 3 * 4 and i["weight_shap_rows"] == 3 * 4 and i["rq1_chunks_missing"] == 0
    assert {p.name for p in (built / "out").iterdir()} >= {"per_query.csv", "transfer.csv", "summary.csv",
                                                           "weight_shap.csv", "hypotheses.json", "integrity.json"}


@pytest.mark.parametrize("ctx, edit, message", [
    ("size-0.50", lambda r: r.remove(next(x for x in r if x["record"] == "explanation" and x["method"] == "V1")),
     "one explanation per method"),
    ("size-0.50", lambda r: next(x for x in r if x["record"] == "explanation" and x["method"] == "V2").update(s_e=[1, 0]),
     "labels on E"),
    ("size-0.50", lambda r: next(x for x in r if x["record"] == "explanation" and x["method"] == "LIME").update(local_pred=9.0),
     "lime's own"),
    ("size-0.80", lambda r: next(x for x in r if x["record"] == "evaluation").update(
        e_index=list(reversed(next(x for x in r if x["record"] == "evaluation")["e_index"]))), "same evaluation rows"),
    ("size-0.50", lambda r: next(x for x in r if x["record"] == "context").update(model_categorical=[0]),
     "categorical columns"),
    ("size-0.25", lambda r: next(x for x in r if x["record"] == "context").update(index_sha256="0" * 64),
     "RQ1's first context"),
])
def test_each_integrity_check_fires(built, ctx, edit, message):
    _rewrite(built / "rq2", 31, 11, ctx, edit)
    i = analyse(str(built / "rq2"), str(built / "out"), str(built / "rq1"))
    assert any(message in e for e in i["errors"]), i["errors"]
    assert not (built / "out" / "per_query.csv").exists()


def test_a_missing_context_is_reported(built):
    import os
    os.remove(R.chunk_paths(str(built / "rq2"), 31, 11, "size-0.50b")[1])
    i = analyse(str(built / "rq2"), str(built / "out"), str(built / "rq1"))
    assert any("size-0.50b" in e and "no finished chunk" in e for e in i["errors"])


def _pair(p_c, p_o, s):
    meta = lambda ctx: {"dataset_id": 1, "seed": 1, "context": ctx}
    ev = lambda p: [{"record": "evaluation", "query": 0, "e_index": list(range(len(p))), "p_e": list(p), "p_x": 0.5}]
    ex = [{"record": "explanation", "method": "V1", "query": 0, "explained": True, "s_e": list(s), "s_x": 1}]
    return transfer_rows(meta("a"), ev(p_c) + ex, meta("b"), ev(p_o))[0]


def test_transfer_by_hand():
    #            labels under C: 1 1 0 0 1 ; under C': 0 1 1 0 1 -> rows 0 and 2 flip
    r = _pair([0.9, 0.8, 0.2, 0.1, 0.6], [0.4, 0.7, 0.6, 0.3, 0.55], [1, 1, 1, 0, 0])
    assert r["delta"] == 0.4 and r["a"] == 0.5 and r["tightness"] == 0.0     # keeps row 0's old label, not row 2's
    assert r["fid_from"] == 0.6 and r["fid_to"] == 0.6
    # margins 0.4 0.3 0.3 0.4 0.1 ; shifts 0.5 0.1 0.4 0.2 0.05 -> rows 0 and 2 within their shift
    assert r["margin_bound"] == 0.4 and r["margin_slack"] == 0.0
    none = _pair([0.9, 0.2], [0.8, 0.3], [1, 1])
    assert none["delta"] == 0.0 and np.isnan(none["a"]) and none["fid_from"] == none["fid_to"]


def test_friedman_and_nemenyi_match_scipy_and_demsars_table():
    from scipy.stats import friedmanchisquare
    rng = np.random.default_rng(0)
    t = rng.random((9, 3))
    f = H.friedman(t, ["a", "b", "c"])
    assert f["p"] == pytest.approx(friedmanchisquare(*t.T).pvalue)
    assert f["nemenyi_cd"] == pytest.approx(2.343 * np.sqrt(3 * 4 / (6 * 9)), abs=1e-3)   # Demsar 2006, q_0.05, k = 3


def _rows(fids, lengths=None):
    out = []
    for (did, ctx, m), v in fids.items():
        for q, x in enumerate(v):
            r = {"dataset_id": did, "seed": 1, "context": ctx, "method": m, "query": q, "explained": True, "fid_e": x}
            if lengths and (did, m) in lengths:
                r["rule_length"] = lengths[(did, m)]
            out.append(r)
    return out


def test_registered_tests_on_known_rows():
    fids, lengths = {}, {}
    for d in range(1, 10):
        for m, base in (("V1", 0.80), ("V2", 0.85), ("LIME", 0.60)):
            fids[(d, "size-0.50", m)] = [base + 0.01 * d] * 3
            for c, shift in (("size-0.25", -0.1), ("size-0.80", 0.1)):
                fids[(d, c, m)] = [base + shift + 0.01 * d] * 3
        lengths[(d, "V1")], lengths[(d, "V2")] = 3.0 + 0.1 * d, 2.0
    res = H.evaluate(_rows(fids, lengths), [], ["size-0.25", "size-0.50", "size-0.80"], "size-0.50")
    assert res["H2.1"]["mean_ranks"] == {"V1": 2.0, "V2": 1.0, "LIME": 3.0} and res["H2.1"]["p"] < 1e-3
    assert res["H2.2"]["datasets_shorter"] == "9/9" and res["H2.2"]["p"] == pytest.approx(1 / 512)
    assert res["H2.3"]["V2"]["datasets_rising"] == "9/9" and res["main_family"]["H2.2"]["supported"]


def test_unexplained_queries_leave_the_paired_comparison_and_case_rule():
    fids = {(31, "size-0.50", m): [0.5, 0.9, 0.7, 0.9] for m in ("V1", "V2", "LIME")}
    rows = _rows(fids)
    for r in rows:
        if r["method"] == "V1" and r["query"] == 2:
            r["explained"] = False; del r["fid_e"]
    assert H.common_queries(rows, "size-0.50") == {(31, 1, 0), (31, 1, 1), (31, 1, 3)}
    case = H.evaluate(rows, [], ["size-0.50"], "size-0.50")["case"]
    # V2 fid_e by (value, query): (0.5, 0) (0.7, 2) (0.9, 1) (0.9, 3) -> lower median is the 2nd
    assert case["query"] == 2 and case["candidates"] == 4


def test_chunk_rows_by_hand():
    meta = {"dataset_id": 1, "seed": 1, "context": "size-0.50", "frac": 0.5, "n_queries": 1, "methods": ["V1"],
            "settings": {"n_eval": 4}, "categorical": []}
    recs = [{"record": "context", "model_categorical": None},
            {"record": "evaluation", "query": 0, "e_index": [0, 1, 2, 3], "p_e": [0.9, 0.2, 0.7, 0.4], "p_x": 0.3},
            {"record": "explanation", "method": "V1", "query": 0, "explained": True, "s_e": [1, 1, 1, 0], "s_x": 1,
             "fidelity_fit": 0.95, "rule_length": 2}]
    rows, _ = chunk_rows(meta, recs)
    r = rows[0]                    # labels on E: 1 0 1 0 ; surrogate 1 1 1 0 -> 3/4; at x: label 0, surrogate 1
    assert r["fid_e"] == 0.75 and r["fid_x"] == 0.0 and r["balanced_fid_e"] == pytest.approx((1.0 + 0.5) / 2)
    assert r["fid_fit"] == 0.95 and r["rule_length"] == 2 and r["e_minority_share"] == 0.5


def test_margin_bound_counts_a_margin_equal_to_the_shift():
    r = _pair([0.75, 0.9], [0.5, 0.95], [1, 1])            # row 0: margin 0.25, shift 0.25, no flip
    assert r["delta"] == 0.0 and r["margin_bound"] == 0.5
