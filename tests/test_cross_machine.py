import json
import os

import numpy as np
import pytest

from scripts import cross_machine as X


def _write_chunk(root, did=37, seed=11, cond="size-0.50", phi=None, ctx_hash="h", table="t", n_m=3, n_q=4):
    d = os.path.join(root, str(did), f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    phi = phi if phi is not None else {(m, q): rng.normal(size=5) for m in range(n_m) for q in range(n_q)}
    with open(os.path.join(d, cond + ".jsonl"), "w", encoding="utf-8") as fh:
        for m in range(n_m):
            fh.write(json.dumps({"record": "context", "m": m, "index_sha256": f"{ctx_hash}{m}"}) + "\n")
        for (m, q), v in phi.items():
            fh.write(json.dumps({"record": "explanation", "m": m, "query": q, "phi": list(map(float, v))}) + "\n")
    json.dump({"table_sha256": table, "query_test_index": list(range(n_q)), "d": 5},
              open(os.path.join(d, cond + ".done.json"), "w"))
    return phi


def test_identical_copies_agree_exactly(tmp_path):
    phi = _write_chunk(str(tmp_path / "a"))
    _write_chunk(str(tmp_path / "b"), phi=phi)
    rows, refused, s = X.run_pair(str(tmp_path / "a"), str(tmp_path / "b"))
    assert not refused and s["chunks_compared"] == 1 and s["cells_compared"] == 12
    assert rows[0]["machine_max"] == 0.0 and rows[0]["ranking_changed"] == 0
    assert rows[0]["other_pairs"] == 2 * 4       # pairs (0,1), (1,2) times 4 queries


def test_a_perturbed_cell_is_measured_and_its_ranking_change_counted(tmp_path):
    phi = _write_chunk(str(tmp_path / "a"))
    other = {k: v.copy() for k, v in phi.items()}
    v = other[(1, 2)]
    v[np.argmin(np.abs(v))] += 10.0              # moves that feature to the top of the ranking
    _write_chunk(str(tmp_path / "b"), phi=other)
    rows, _, s = X.run_pair(str(tmp_path / "a"), str(tmp_path / "b"))
    assert rows[0]["machine_max"] == pytest.approx(10.0)
    assert rows[0]["ranking_changed"] == 1 and s["ranking_changed"] == 1
    assert rows[0]["machine_median"] == 0.0


def test_other_median_is_the_change_between_neighbouring_contexts(tmp_path):
    phi = {(m, q): np.full(5, float(m)) for m in range(3) for q in range(2)}
    _write_chunk(str(tmp_path / "a"), phi=phi, n_q=2)
    _write_chunk(str(tmp_path / "b"), phi=phi, n_q=2)
    rows, _, _ = X.run_pair(str(tmp_path / "a"), str(tmp_path / "b"))
    assert rows[0]["other_median"] == 1.0


@pytest.mark.parametrize("field", ["ctx_hash", "table"])
def test_different_contexts_or_tables_are_refused_and_the_tool_fails(tmp_path, field, capsys):
    phi = _write_chunk(str(tmp_path / "a"))
    _write_chunk(str(tmp_path / "b"), phi=phi, **{field: "other"})
    rows, refused, s = X.run_pair(str(tmp_path / "a"), str(tmp_path / "b"))
    assert rows == [] and len(refused) == 1 and s["chunks_compared"] == 0
    assert X.main(["--a", str(tmp_path / "a"), "--b", str(tmp_path / "b"), "--out", str(tmp_path / "o")]) == 1


def test_no_chunk_in_common_is_a_failure_not_a_pass(tmp_path):
    _write_chunk(str(tmp_path / "a"), did=37)
    _write_chunk(str(tmp_path / "b"), did=15)
    assert X.main(["--a", str(tmp_path / "a"), "--b", str(tmp_path / "b"), "--out", str(tmp_path / "o")]) == 1


def test_resampling_verdicts_flag_a_changed_verdict(tmp_path):
    for side, verdict in (("a", "bootstrap less stable"), ("b", "no difference")):
        os.makedirs(tmp_path / side)
        for name in X.RESAMPLING:
            json.dump({"datasets": {"37": {"verdict": verdict, "mean_D": 0.0, "D_ci95": [0, 0]},
                                    "1464": {"verdict": "same", "mean_D": 0.0, "D_ci95": [0, 0]}}},
                      open(tmp_path / side / name, "w"))
    rows = X.resampling_verdicts(str(tmp_path / "a"), str(tmp_path / "b"))
    assert len(rows) == 4 and sum(r["same_verdict"] for r in rows) == 2
    assert {r["dataset_id"] for r in rows if not r["same_verdict"]} == {37}


def _evidence_file(path, dids):
    json.dump({"datasets": {str(d): {"decided_on": "phi", "n_queries": 2, "phi": {"stats": {
        "other": {"median": 1.0}, "doubled": {"median": 0.25}, "half_doubled": {"median": 0.5}}}} for d in dids}},
        open(path, "w"))


def test_evidence_compares_machine_a_datasets_and_lists_the_rest(tmp_path):
    for side, dids in (("a", [37]), ("b", [37, 38])):
        os.makedirs(tmp_path / side)
        for name in X.EVIDENCE:
            _evidence_file(tmp_path / side / name, dids)
    rows = X.evidence_ratios(str(tmp_path / "a"), str(tmp_path / "b"))
    compared = [r for r in rows if not r.get("only_b")]
    assert len(compared) == 3 and all(r["evidence_ratio_a"] == r["evidence_ratio_b"] == 0.25 for r in compared)
    assert {r["dataset_id"] for r in rows if r.get("only_b")} == {38}


def test_a_machine_a_dataset_missing_on_b_is_reported_as_missing(tmp_path):
    for side, dids in (("a", [37, 15]), ("b", [37])):
        os.makedirs(tmp_path / side)
        for name in X.EVIDENCE:
            _evidence_file(tmp_path / side / name, dids)
    rows = X.evidence_ratios(str(tmp_path / "a"), str(tmp_path / "b"))
    assert [r["evidence_ratio_b"] for r in rows if r["dataset_id"] == 15] == [None, None, None]
