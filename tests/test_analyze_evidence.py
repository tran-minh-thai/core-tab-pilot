"""The evidence analysis: ratios by hand, the saturation flag, and refusals."""
from __future__ import annotations
import json

import pytest

from scripts.analyze_evidence import analyse


def _result(fp=True, datasets=("1", "2")):
    def ds(on, doubled, other, half, exact):
        st = {"doubled": {"max": 1.0, "median": doubled}, "other": {"max": 1.0, "median": other},
              "half_doubled": {"max": 1.0, "median": half}, "permuted": {"max": 0.0, "median": 0.0}}
        if exact:
            st["doubled"]["queries_with_another_ranking"] = 15
            st["other"]["queries_with_another_ranking"] = 30
        return {"decided_on": on, on: {"stats": st}, "n_queries": 30, "resolved_fingerprint": [str(fp)]}
    out = {"1": ds("phi", 0.03, 0.06, 0.012, True), "2": ds("prob", 0.05, 4e-4, 1e-4, False)}
    return {"fingerprint": fp, "datasets": {k: v for k, v in out.items() if k in datasets}}


def _write(tmp_path, seeds, **kw):
    for s in seeds:
        json.dump(_result(**kw), open(tmp_path / f"duplication_check_s{s}.json", "w"))


def test_ratios_by_hand_and_saturation(tmp_path):
    _write(tmp_path, (11, 22))
    r = analyse(str(tmp_path), str(tmp_path / "out"), (11, 22), [1, 2])
    assert r["errors"] == []
    d1, d2 = r["datasets"]["1"], r["datasets"]["2"]
    assert d1["evidence_ratio"]["median"] == pytest.approx(0.5) and d1["half_ratio"]["median"] == pytest.approx(0.2)
    assert d1["ranking_changed"]["median"] == 0.5 and d1["ranking_changed_other"]["median"] == 1.0
    assert not d1["saturated"] and d2["saturated"] and d2["evidence_ratio"]["median"] == pytest.approx(125.0)
    assert r["usable"] == 1 and r["median_ratio_at_least_half"] == "1/1"          # the saturated one is left out
    assert (tmp_path / "out" / "evidence_by_seed.csv").exists()


@pytest.mark.parametrize("kw, seeds, message", [
    ({}, (11,), "duplication_check_s22.json does not exist"),
    ({"fp": False}, (11, 22), "fingerprint"),
    ({"datasets": ("1",)}, (11, 22), "lacks datasets ['2']"),
])
def test_refusals(tmp_path, kw, seeds, message):
    _write(tmp_path, seeds, **kw)
    r = analyse(str(tmp_path), str(tmp_path / "out"), (11, 22), [1, 2])
    assert any(message in e for e in r["errors"]) and not (tmp_path / "out" / "evidence_by_seed.csv").exists()
