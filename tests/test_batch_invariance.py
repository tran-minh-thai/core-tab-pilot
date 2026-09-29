"""The batch-invariance diagnosis tells apart the three ways a model can depend on its call.

"single" trips for any dependence on the call; "companions" (equal call size) trips only when a
row's score depends on the other rows, which is what separates rounding from real dependence."""
from __future__ import annotations
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scripts.batch_invariance as BI
from src.models import SklearnContextModel


def _pools():
    X, y = make_classification(n_samples=260, n_features=5, n_informative=3, n_redundant=0, random_state=2)
    return {"toy": (X[:200], y[:200], X[200:200 + BI.N_QUERIES], None)}


def _factory(kind):
    class Model(LogisticRegression):
        calls = 0

        def predict_proba(self, X):
            p = super().predict_proba(X)
            if kind == "call_size":        # rounding that depends on how many rows share the call:
                shift = 1e-6 * len(X)      # every call size differs, not just one row against many
            elif kind == "cross_row":      # a row's score depends on the other rows of the call
                shift = 1e-3 * float(np.tanh(np.mean(X[:, 0])))
            elif kind == "random":         # a different result on every call
                Model.calls += 1
                shift = 1e-4 * np.random.default_rng(Model.calls).normal(size=len(X))[:, None]
            else:
                shift = 0.0
            return np.clip(p + np.hstack([-np.ones((len(X), 1)), np.ones((len(X), 1))]) * shift, 0, 1)
    return lambda precision, categorical: SklearnContextModel(lambda: Model(max_iter=1000))


@pytest.mark.parametrize("kind, flagged", [
    ("exact", set()),
    ("call_size", {"single"}),
    ("cross_row", {"single", "companions"}),   # one row alone also has different companions
    ("random", {"repeat", "single", "companions"}),
])
def test_each_kind_of_dependence_trips_exactly_its_measure(tmp_path, kind, flagged):
    r = BI.run(_pools(), _factory(kind), str(tmp_path))
    for precision in BI.PRECISIONS:
        m = r["pools"]["toy"][precision]
        tripped = {k for k in ("repeat", "single", "companions") if m[k] > BI.BATCH_TOL}
        assert tripped == flagged, (kind, precision, {k: m[k] for k in ("repeat", "single", "companions")})
        assert m["passes"] == (not (flagged & {"single", "companions"}))
        assert m["n_queries"] == BI.N_QUERIES
    assert r["verdict"] == {p: not (flagged & {"single", "companions"}) for p in BI.PRECISIONS}


def test_exact_model_gives_identical_shapley_values_and_a_nonzero_scale(tmp_path):
    r = BI.run(_pools(), _factory("exact"), str(tmp_path))
    m = r["pools"]["toy"]["float32"]
    assert m["shapley_max_abs_diff"] < 1e-12 and m["shapley_rank_changes"] == 0
    assert m["between_context_median_abs_diff"] > 1e-4          # the two contexts do differ
    assert r["pools"]["toy"]["precision_shapley_max_abs_diff"] < 1e-12


def test_refuses_to_overwrite(tmp_path):
    BI.run(_pools(), _factory("exact"), str(tmp_path))
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        BI.run(_pools(), _factory("exact"), str(tmp_path))
