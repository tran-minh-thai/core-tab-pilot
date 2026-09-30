"""RQ1 core: conditions, record counts, the baseline decomposition, resume and provenance."""
from __future__ import annotations
import json
import os

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

from src import rq1 as R
from src.exact_shapley import exact_shapley_values
from src.explainers import ShapiqTabPFNExplainer
from src.models import SklearnContextModel

CODE = {"code_sha256": "c0de", "commit": "abc"}
LEVELS = dict(size_levels=(0.25, 0.5), reference_size=0.5, ratio_levels=(0.5,))


def _data(d=4, n=300, seed=0):
    X, y = make_classification(n_samples=n, n_features=d, n_informative=min(d, 3), n_redundant=0,
                               weights=[0.7], random_state=seed)
    return X[:220], y[:220], X[220:]


def _load(d=4, sha="t4b1e"):
    def load(did, seed):
        Xp, yp, Xt = _data(d, seed=did)
        return sha, Xp, yp, Xt, []
    return load


model_factory = lambda cat: SklearnContextModel(lambda: LogisticRegression(max_iter=1000))
explainer_factory = lambda rs, cat: ShapiqTabPFNExplainer(method="impute", max_budget=64, class_index=1,
                                                         random_state=rs)


def _plan(dids=(1,), seeds=(5,), exact=True):
    conds = R.plan_conditions(exact=exact, **LEVELS)
    return [(did, s, c) for did in dids for s in seeds for c in conds]


def _run(root, plan, exact_max_d=13, **kw):
    return R.run_plan(plan, _load(), model_factory, explainer_factory, str(root), M=4, n_queries=5,
                      exact_max_d=exact_max_d, code=CODE, log=lambda *a: None, **kw)


def _records(root, did, seed, cond):
    return [json.loads(l) for l in open(R.chunk_paths(str(root), did, seed, cond)[0])]


def test_conditions_and_reference_rule():
    names = [c.name for c in R.plan_conditions(exact=True, **LEVELS)]
    assert names == ["size-0.25", "size-0.50", "ratio-0.50x"]
    assert [c.name for c in R.plan_conditions(exact=False, **LEVELS)][-1] == "explainer"
    with pytest.raises(ValueError, match="reference size"):
        R.plan_conditions((0.25, 0.8), 0.5, (0.5,), exact=True)


def test_decomposition_is_exact_and_isolates_each_source():
    rng = np.random.default_rng(0)
    p00, pmm, pm0, p0m = rng.normal(size=(4, 7))
    model, base = R.decompose(p00, pmm, pm0, p0m)
    assert np.allclose(model + base, pmm - p00, atol=1e-15)
    model, base = R.decompose(p00, p0m, p00, p0m)          # f unchanged: only the baseline moved
    assert np.allclose(model, 0) and np.allclose(base, p0m - p00)
    model, base = R.decompose(p00, pm0, pm0, p00)          # baseline unchanged: only f moved
    assert np.allclose(base, 0) and np.allclose(model, pm0 - p00)


def test_record_counts_exact_path(tmp_path):
    out = _run(tmp_path, _plan())
    assert out == {"planned": 3, "already_done": 0, "ran": 3, "remaining": 0}
    recs = _records(tmp_path, 1, 5, "size-0.50")
    kinds = [r["record"] for r in recs]
    assert kinds.count("context") == 4 and kinds.count("explanation") == 4 * 5 and kinds.count("cross") == 3 * 5
    done = json.load(open(R.chunk_paths(str(tmp_path), 1, 5, "size-0.50")[1]))
    assert done["records"] == {"context": 4, "explanation": 20, "cross": 15}
    assert done["shapley"] == "exact" and done["cross_terms"] and "seconds" not in done
    ctx = [r for r in _records(tmp_path, 1, 5, "size-0.50") if r["record"] == "context"]
    assert all("model_categorical" in r and r["model_categorical"] is None for r in ctx)   # stand-in
    queries = {c.name: json.load(open(R.chunk_paths(str(tmp_path), 1, 5, c.name)[1]))["query_test_index"]
               for c in R.plan_conditions(exact=True, **LEVELS)}
    assert len({tuple(v) for v in queries.values()}) == 1 and len(queries["size-0.50"]) == 5   # paired


def test_cross_terms_match_an_independent_computation(tmp_path):
    """phi(f_m, b_0) and phi(f_0, b_m), recomputed from the drawn rows through another code path."""
    _run(tmp_path, _plan())
    Xp, yp, Xt = _data(seed=1)
    done = json.load(open(R.chunk_paths(str(tmp_path), 1, 5, "size-0.50")[1]))
    queries = Xt[done["query_test_index"]]
    ctx = R.draw_contexts(Xp, yp, R.Condition("size-0.50", "size", 0.5), 4, R.condition_rng(5, 1, "size-0.50"))
    fits = [LogisticRegression(max_iter=1000).fit(X, y) for X, y, _ in ctx]
    recs = _records(tmp_path, 1, 5, "size-0.50")
    checked = 0
    for r in (r for r in recs if r["record"] == "cross"):
        m, q = r["m"], r["query"]
        pm0 = exact_shapley_values(lambda Z: fits[m].predict_proba(Z)[:, 1], ctx[0][0], queries[q:q + 1])[0]
        p0m = exact_shapley_values(lambda Z: fits[0].predict_proba(Z)[:, 1], ctx[m][0], queries[q:q + 1])[0]
        assert np.abs(pm0 - r["phi_m_base0"]).max() < 1e-12 and np.abs(p0m - r["phi_0_basem"]).max() < 1e-12
        checked += 1
    assert checked == 15
    expl = {(r["m"], r["query"]): np.array(r["phi"]) for r in recs if r["record"] == "explanation"}
    for r in (r for r in recs if r["record"] == "cross"):
        model, base = R.decompose(expl[(0, r["query"])], expl[(r["m"], r["query"])], r["phi_m_base0"], r["phi_0_basem"])
        assert np.allclose(model + base, expl[(r["m"], r["query"])] - expl[(0, r["query"])], atol=1e-14)


def test_approximate_path_and_explainer_condition(tmp_path):
    out = _run(tmp_path, _plan(exact=False), exact_max_d=3)            # d = 4 > 3: approximate
    assert out["ran"] == 4
    size = _records(tmp_path, 1, 5, "size-0.50")
    assert [r["record"] for r in size].count("cross") == 0
    expl = _records(tmp_path, 1, 5, "explainer")
    assert [r["record"] for r in expl].count("explainer") == 4 * 5
    first_ref = next(r for r in size if r["record"] == "context" and r["m"] == 0)
    ctx = next(r for r in expl if r["record"] == "context")
    assert ctx["index_sha256"] == first_ref["index_sha256"]              # the same context
    runs = np.array([[r["phi"] for r in expl if r["record"] == "explainer" and r["query"] == 0]])
    assert runs.shape == (1, 4, 4)


def test_ratio_condition_has_the_intended_class_counts(tmp_path):
    _run(tmp_path, _plan())
    Xp, yp, _ = _data(seed=1)
    p_min = min(np.bincount(yp)) / len(yp)
    size = round(0.5 * len(yp))
    for r in (r for r in _records(tmp_path, 1, 5, "ratio-0.50x") if r["record"] == "context"):
        assert r["size"] == size and min(r["class_counts"]) == round(0.5 * p_min * size)
        assert r["distinct_fraction"] == 1.0


def test_resume_gives_the_same_bytes_as_one_run(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    _run(one, _plan(seeds=(5, 6)))
    first = _run(two, _plan(seeds=(5, 6)), max_minutes=1e-9)            # stops before the first chunk
    assert first["ran"] == 0 and first["remaining"] == 6
    second = _run(two, _plan(seeds=(5, 6)))
    assert second == {"planned": 6, "already_done": 0, "ran": 6, "remaining": 0}
    third = _run(two, _plan(seeds=(5, 6)))
    assert third["already_done"] == 6 and third["ran"] == 0
    for did, s, c in _plan(seeds=(5, 6)):
        a, b = R.chunk_paths(str(one), did, s, c.name)[0], R.chunk_paths(str(two), did, s, c.name)[0]
        assert open(a, "rb").read() == open(b, "rb").read()


def test_broken_chunk_is_rerun_and_foreign_chunks_are_refused(tmp_path):
    _run(tmp_path, _plan())
    path = R.chunk_paths(str(tmp_path), 1, 5, "size-0.25")[0]
    good = open(path, "rb").read()
    open(path, "ab").write(b"{}\n")
    assert R.chunk_status(str(tmp_path), 1, 5, "size-0.25", "t4b1e", "c0de") == "broken"
    assert _run(tmp_path, _plan())["ran"] == 1 and open(path, "rb").read() == good
    with pytest.raises(SystemExit, match="different table"):
        R.run_plan(_plan(), _load(sha="other"), model_factory, explainer_factory, str(tmp_path), 4, 5, 13,
                   CODE, log=lambda *a: None)
    with pytest.raises(SystemExit, match="other code"):
        R.run_plan(_plan(), _load(), model_factory, explainer_factory, str(tmp_path), 4, 5, 13,
                   {"code_sha256": "new", "commit": "def"}, log=lambda *a: None)
    out = R.run_plan(_plan(), _load(), model_factory, explainer_factory, str(tmp_path), 4, 5, 13,
                     {"code_sha256": "new", "commit": "def"}, allow_mixed_code=True, log=lambda *a: None)
    assert out["already_done"] == 3


def test_efficiency_guard(tmp_path, monkeypatch):
    real = R.shapley_from_game_values
    monkeypatch.setattr(R, "shapley_from_game_values", lambda v, d: real(v, d) * 1.01)
    with pytest.raises(RuntimeError, match="efficiency"):
        _run(tmp_path, _plan())


def test_bootstrap_condition_draws_full_size_contexts_with_repeats(tmp_path):
    conds = R.plan_conditions(exact=True, bootstrap=True, **LEVELS)
    assert [c.name for c in conds][-1] == "bootstrap-1.00"
    plan = [(1, 5, c) for c in conds]
    _run(tmp_path, plan)
    Xp, yp, _ = _data(seed=1)
    ctx = [r for r in _records(tmp_path, 1, 5, "bootstrap-1.00") if r["record"] == "context"]
    assert len(ctx) == 4 and all(r["size"] == len(yp) for r in ctx)
    assert all(0.55 < r["distinct_fraction"] < 0.72 for r in ctx)            # about 1 - 1/e distinct
    assert all(r["class_counts"] == [int((yp == 0).sum()), int((yp == 1).sum())] for r in ctx)   # stratified
    queries = {c.name: json.load(open(R.chunk_paths(str(tmp_path), 1, 5, c.name)[1]))["query_test_index"] for c in conds}
    assert len({tuple(v) for v in queries.values()}) == 1                     # paired with the size levels


@pytest.mark.parametrize("mode, with_cross", [("all", {"size-0.25", "size-0.50", "ratio-0.50x", "bootstrap-1.00"}),
                                              ("reference", {"size-0.50"}), ("none", set())])
def test_cross_term_modes(tmp_path, mode, with_cross):
    plan = [(1, 5, c) for c in R.plan_conditions(exact=True, bootstrap=True, **LEVELS)]
    _run(tmp_path, plan, cross_terms=mode, reference=R.reference_name(0.5))
    got = {c.name for _, _, c in plan
           if any(r["record"] == "cross" for r in _records(tmp_path, 1, 5, c.name))}
    assert got == with_cross
    for _, _, c in plan:
        done = json.load(open(R.chunk_paths(str(tmp_path), 1, 5, c.name)[1]))
        assert done["cross_terms"] == (c.name in with_cross)


def test_reference_mode_needs_the_reference_name():
    with pytest.raises(ValueError, match="reference condition name"):
        R.wants_cross_terms(R.Condition("size-0.50", "size", 0.5), "reference", None)
