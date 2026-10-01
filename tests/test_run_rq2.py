"""The RQ2 runner: chunks, resume, refusal of other code, completion marker, result tree."""
from __future__ import annotations
import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import config as C
import scripts.run_rq2 as RR
from src import rq1 as R
from src.models import SklearnContextModel


def _load(did, seed):
    X, y = make_classification(n_samples=300, n_features=4, n_informative=3, n_redundant=0, random_state=did)
    return f"table-{did}", X[:210], y[:210], X[210:], []


FACTORY = lambda cat: SklearnContextModel(lambda: LogisticRegression(max_iter=500))


@pytest.fixture(autouse=True)
def _small(monkeypatch):
    monkeypatch.setattr(C, "RQ2_LIME_SAMPLES", 200)
    monkeypatch.setattr(C, "RQ2_N_EVAL", 8)


def test_runs_every_chunk_once_and_resumes(tmp_path):
    plan = RR.build_plan([3, 4], [11])
    assert len(plan) == 2 * 4 and {c[0] for _, _, c in plan} == {"size-0.25", "size-0.50", "size-0.80", "size-0.50b"}
    code = {"code_sha256": "c1"}
    r = RR.run_plan(plan, _load, FACTORY, str(tmp_path), 5, code, log=lambda *a: None)
    assert r == {"planned": 8, "already_done": 0, "ran": 8, "remaining": 0}
    meta = json.load(open(R.chunk_paths(str(tmp_path), 3, 11, "size-0.50b")[1]))
    assert meta["which"] == 1 and meta["settings"]["n_eval"] == 8 and meta["records"]["explanation"] == 5 * 3
    assert meta["e_digest"] == json.load(open(R.chunk_paths(str(tmp_path), 3, 11, "size-0.80")[1]))["e_digest"]
    again = RR.run_plan(plan, _load, FACTORY, str(tmp_path), 5, code, log=lambda *a: None)
    assert again["ran"] == 0 and again["already_done"] == 8
    with pytest.raises(SystemExit, match="other code"):
        RR.run_plan(plan, _load, FACTORY, str(tmp_path), 5, {"code_sha256": "c2"}, log=lambda *a: None)


def test_time_budget_stops_before_a_new_chunk(tmp_path):
    plan = RR.build_plan([3], [11])
    r = RR.run_plan(plan, _load, FACTORY, str(tmp_path), 3, {"code_sha256": "c"}, max_minutes=1e-9, log=lambda *a: None)
    assert r["ran"] <= 1 and r["remaining"] >= len(plan) - 1


def test_marker_root_and_settings():
    assert RR.completion_marker(None, list(C.RQ2_SEEDS), None, None) == "COMPLETE"
    assert RR.completion_marker([37], list(C.RQ2_SEEDS), None, None) is None
    assert RR.completion_marker([37], [11], None, "SIGNAL") == "SIGNAL"
    with pytest.raises(SystemExit, match="reserved"):
        RR.completion_marker([37], [11], None, "COMPLETE")
    assert RR.root_dir(30, "tabpfn").startswith(C.RQ2_RESULTS_DIR + "/")
    assert RR.root_dir(30, "tabpfn", probe=True).startswith(C.RESULTS_DIR + "/")
    assert RR.root_dir(30, "sklearn").startswith(C.RESULTS_DIR + "/") and RR.root_dir(30, "sklearn").endswith("_sklearn")
    s = RR.settings(2000)
    assert s["broad_k"] == C.RQ2_BROAD_K_MAX and s["perm_repeats"] == C.RQ2_PERM_REPEATS
    assert RR.settings(100)["broad_k"] == C.LOCAL_NBHD_MIN
