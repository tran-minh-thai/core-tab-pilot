"""The typing check tells a frozen column typing from a re-inferred one, and knows when it cannot."""
from __future__ import annotations
import json
from types import SimpleNamespace

import numpy as np
import pytest

import scripts.typing_check as TC
from scripts.run_round import Stop, check_typing_frozen


def _factory(respects_freeze=True):
    """A stand-in whose schema follows TabPFN's rule: undeclared columns with < 4 values become
    categorical, unless the typing is frozen (and the stand-in respects it)."""
    def make(declared, freeze):
        class Est:
            def fit_estimator(self, X, y):
                inferred = {j for j in range(X.shape[1]) if len(np.unique(X[:, j])) < 4}
                cats = set(declared) if (freeze and respects_freeze) else set(declared) | inferred
                feats = [SimpleNamespace(modality=SimpleNamespace(name="CATEGORICAL" if j in cats else "NUMERICAL"))
                         for j in range(X.shape[1])]
                return SimpleNamespace(inferred_feature_schema_=SimpleNamespace(features=feats))
        return Est()
    return make


def _pool(seed=0, n=800):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.3).astype(int)
    col = rng.choice([0.0, 1.0, 2.0, 3.0], size=n, p=[0.6, 0.3, 0.09, 0.01])   # 4 values, one rare
    return np.column_stack([rng.normal(size=n), col, rng.integers(0, 5, n)]), y


def test_frozen_and_discriminating():
    X, y = _pool()
    r = TC.run(X, y, [2], 1, _factory())
    assert r["n_few"] == TC.PER_KIND and r["n_full"] == TC.PER_KIND
    assert r["frozen"] and r["discriminates"]
    assert all(c["frozen"] == [2] for c in r["contexts"])


def test_a_model_that_ignores_the_freeze_fails():
    X, y = _pool()
    assert not TC.run(X, y, [2], 1, _factory(respects_freeze=False))["frozen"]


def test_round_check(tmp_path):
    p = tmp_path / "t.json"
    with pytest.raises(Stop, match="was not written"):
        check_typing_frozen(str(p))
    p.write_text(json.dumps({"contexts": [], "frozen": True, "discriminates": True}))
    with pytest.raises(Stop, match="no context"):
        check_typing_frozen(str(p))
    p.write_text(json.dumps({"contexts": [{}], "frozen": False, "discriminates": True, "declared": [1]}))
    with pytest.raises(Stop, match="still re-typed"):
        check_typing_frozen(str(p))
    p.write_text(json.dumps({"contexts": [{}, {}], "frozen": True, "discriminates": False}))
    assert "UNTESTED" in check_typing_frozen(str(p))
    p.write_text(json.dumps({"contexts": [{}, {}], "frozen": True, "discriminates": True}))
    assert "passed: declared columns kept in 2/2" in check_typing_frozen(str(p))


def test_data_without_a_low_cardinality_column_cannot_discriminate():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=600), rng.integers(0, 9, 600)])     # 9 values in every context
    y = (rng.random(600) < 0.3).astype(int)
    r = TC.run(X, y, [], 1, _factory())
    assert r["n_few"] == 0 and r["frozen"] and not r["discriminates"]
