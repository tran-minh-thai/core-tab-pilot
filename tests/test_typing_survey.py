import numpy as np
import pytest

from scripts import typing_survey as TS
from src import rq1 as R


def _pool(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = np.c_[rng.normal(size=n), rng.integers(0, 4, size=n)]
    y = (rng.random(n) < 0.3).astype(int)
    return X, y


def test_counts_contexts_whose_inferred_typing_differs():
    X, y = _pool()
    cond = R.Condition("size-0.25", "size", 0.25)
    # stand-in for TabPFN: column 1 is categorical when it holds at most 3 distinct values
    fit = lambda Xc, yc: [1] if len(np.unique(Xc[:, 1])) <= 3 else []
    res = TS.survey_condition(cond, X, y, [], 50, 11, 1, fit)
    expect = sum(len(np.unique(Xc[:, 1])) <= 3 for Xc, _, _ in R.draw_contexts(X, y, cond, 50, TS.survey_rng(11, 1, cond.name)))
    assert res["contexts"] == 50 and res["differ"] == expect and res["columns"].get("1", 0) == expect
    res_decl = TS.survey_condition(cond, X, y, [1], 50, 11, 1, fit)
    assert res_decl["differ"] == 50 - expect


def test_a_model_without_schema_stops():
    X, y = _pool()
    with pytest.raises(RuntimeError):
        TS.survey_condition(R.Condition("size-0.50", "size", 0.5), X, y, [], 3, 11, 1, lambda Xc, yc: None)


def test_survey_stream_is_not_the_rq1_stream():
    a = TS.survey_rng(11, 37, "size-0.50").random(5)
    b = R.condition_rng(11, 37, "size-0.50").random(5)
    assert not np.allclose(a, b)
