"""RQ2 core: the contexts and queries are RQ1's, E is the nearest held-out rows, the LIME wrapper
reproduces lime's own local model, and the chunk records are complete."""
from __future__ import annotations
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Ridge

from src import rq1 as R
from src import rq2 as Q
from src.models import SklearnContextModel
from src.neighbourhood import mixed

ST = {"n_eval": 12, "neighborhood_frac": 0.05, "max_depth": 4, "top_k": 5, "broad_k": 60,
      "perm_repeats": 2, "lime_samples": 300, "lime_features": 3}


def _data(seed=0):
    X, y = make_classification(n_samples=400, n_features=5, n_informative=3, n_redundant=0, random_state=seed)
    X[:, 4] = np.round(np.clip(X[:, 4], -1, 1))
    return X[:280], y[:280], X[280:]


@pytest.mark.parametrize("frac, which", [(0.25, 0), (0.5, 0), (0.5, 1), (0.8, 0)])
def test_contexts_are_rq1s(frac, which):
    Xp, yp, _ = _data()
    cond = R.Condition(R.reference_name(frac), "size", frac)
    rq1 = R.draw_contexts(Xp, yp, cond, 10, R.condition_rng(11, 37, cond.name))[which]
    got = Q.draw_context(Xp, yp, 11, 37, frac, which)
    assert np.array_equal(got[2], rq1[2]) and np.array_equal(got[0], rq1[0])


def test_queries_are_rq1s(tmp_path):
    Xp, yp, Xt = _data()
    load = lambda did, seed: ("t", Xp, yp, Xt, [])
    plan = [(5, 11, R.Condition("size-0.50", "size", 0.5))]
    R.run_plan(plan, load, lambda c: SklearnContextModel(lambda: LogisticRegression(max_iter=500)),
               None, str(tmp_path), M=2, n_queries=7, exact_max_d=10, code={"code_sha256": "c"},
               cross_terms="none", log=lambda *a: None)
    import json
    meta = json.load(open(R.chunk_paths(str(tmp_path), 5, 11, "size-0.50")[1]))
    assert meta["query_test_index"] == Q.query_index(len(Xt), 7, 11).tolist()


def test_context_names_and_broad_k():
    assert Q.context_names((0.8, 0.25, 0.5), 0.5) == [("size-0.25", 0.25, 0), ("size-0.50", 0.5, 0),
                                                      ("size-0.80", 0.8, 0), ("size-0.50b", 0.5, 1)]
    assert Q.context_names((0.25, 0.5), 0.5, second_reference=False)[-1][0] == "size-0.50"
    assert Q.broad_k(100, 0.25, 50, 500) == 50 and Q.broad_k(1000, 0.25, 50, 500) == 250
    assert Q.broad_k(4000, 0.25, 50, 500) == 500 and Q.broad_k(30, 0.25, 50, 500) == 30


def test_evaluation_set_is_the_nearest_other_test_rows():
    _, _, Xt = _data()
    e = Q.evaluation_index(Xt, 3, [4], 12)
    d = mixed(Xt, Xt[3], [4]); d[3] = np.inf
    assert 3 not in e and len(e) == 12 and set(e) == set(np.argsort(d, kind="stable")[:12])
    assert d[e].max() <= np.delete(d, e).min()


def test_lime_wrapper_reproduces_limes_own_local_model():
    Xp, yp, Xt = _data(1)
    est = LogisticRegression(max_iter=500).fit(Xp, yp)
    seen = {}

    class Recording(Ridge):
        def fit(self, X, y, sample_weight=None):
            seen["binary"] = np.asarray(X).copy()
            out = super().fit(X, y, sample_weight=sample_weight)
            seen["coef"] = self.coef_.copy()
            return out

    def predict_fn(Z):
        seen["samples"] = np.asarray(Z).copy()
        return est.predict_proba(Z)

    lime = Q.LimeSurrogate(Xp, [4], n_features=3, n_samples=400, random_state=5)
    x = Xt[0]
    exp = lime.explainer.explain_instance(x, predict_fn, labels=(1,), num_features=3, num_samples=400,
                                          model_regressor=Recording(alpha=1, fit_intercept=True))
    lime2 = Q.LimeSurrogate(Xp, [4], n_features=3, n_samples=400, random_state=5)
    r = lime2.explain(x, est.predict_proba)
    assert list(zip(r["features"], r["coefficients"])) == [(int(j), float(c)) for j, c in exp.local_exp[1]]
    # lime fits its ridge on the selected features in selection order, then sorts them by |coef|:
    # recover that order by matching each fitted coefficient to its (feature, coefficient) pair
    by_coef = {float(c): int(j) for j, c in exp.local_exp[1]}
    used = [by_coef[float(c)] for c in seen["coef"]]
    assert sorted(used) == sorted(r["features"])
    mine = (lime2._bins(seen["samples"])[:, used] == lime2._bins(x)[0][used]).astype(float)
    assert np.array_equal(mine, seen["binary"])                             # the indicators lime's ridge saw
    assert np.allclose(lime2.predict_value(r, x[None]), r["local_pred"], atol=1e-12)
    assert np.allclose(lime2.predict_value(r, seen["samples"]),
                       r["intercept"] + seen["binary"] @ seen["coef"], atol=1e-12)     # lime's own fitted model
    rev = slice(None, None, -1)                    # lime puts x first; on rows without x first as well
    assert np.allclose(lime2.predict_value(r, seen["samples"][rev]),
                       (r["intercept"] + seen["binary"] @ seen["coef"])[rev], atol=1e-12)


def test_chunk_records_are_complete():
    Xp, yp, Xt = _data()
    X_c, y_c, idx = Q.draw_context(Xp, yp, 11, 1, 0.5, 0)
    est = SklearnContextModel(lambda: LogisticRegression(max_iter=500)).fit_estimator(X_c, y_c)
    q = Q.query_index(len(Xt), 3, 11)
    recs = Q.run_chunk(X_c, y_c, idx, len(yp), Xt, q, [4], est, 11, "size-0.50", ST)
    ev = [r for r in recs if r["record"] == "evaluation"]
    ex = [r for r in recs if r["record"] == "explanation"]
    assert len(ev) == 3 and len(ex) == 9 and {r["method"] for r in ex} == set(Q.METHODS)
    for r in ev:
        assert len(r["e_index"]) == ST["n_eval"] and np.allclose(r["p_e"], est.predict_proba(Xt[r["e_index"]])[:, 1])
    for r in ex:
        assert r["explained"] and len(r["s_e"]) == ST["n_eval"] and r["s_x"] in (0, 1)
    assert all("weights" in r for r in ex if r["method"] == "V2") and not any("weights" in r for r in ex if r["method"] == "V1")
    assert all(abs(r["local_pred"] - r["local_pred_recomputed"]) < 1e-12 for r in ex if r["method"] == "LIME")


def test_a_one_label_black_box_is_recorded_not_explained():
    Xp, yp, Xt = _data()
    X_c, y_c, idx = Q.draw_context(Xp, yp, 11, 1, 0.5, 0)
    est = SklearnContextModel(lambda: DummyClassifier(strategy="constant", constant=1)).fit_estimator(X_c, y_c)
    recs = Q.run_chunk(X_c, y_c, idx, len(yp), Xt, Q.query_index(len(Xt), 2, 11), [4], est, 11, "size-0.50", ST)
    trees = [r for r in recs if r["record"] == "explanation" and r["method"] != "LIME"]
    assert trees and all(not r["explained"] and "one label" in r["reason"] and "s_e" not in r for r in trees)


def test_v1_is_the_unweighted_explainer_and_v2_the_weighted_one():
    from src.waraucana import WAraucana
    Xp, yp, Xt = _data()
    X_c, y_c, idx = Q.draw_context(Xp, yp, 11, 1, 0.5, 0)
    est = SklearnContextModel(lambda: LogisticRegression(max_iter=500)).fit_estimator(X_c, y_c)
    q = Q.query_index(len(Xt), 2, 11)
    recs = Q.run_chunk(X_c, y_c, idx, len(yp), Xt, q, [4], est, 11, "size-0.50", ST)
    for method, weighted in (("V1", False), ("V2", True)):
        rec = next(r for r in recs if r["record"] == "explanation" and r["method"] == method and r["query"] == 0)
        wa = WAraucana(X_c, y_c, est, [4], use_weighting=weighted, neighborhood_frac=ST["neighborhood_frac"],
                       max_depth=ST["max_depth"], top_k=ST["top_k"], random_state=Q.method_seed(11, "size-0.50", method, 0),
                       broad_k=ST["broad_k"], perm_repeats=ST["perm_repeats"])
        r = wa.explain(Xt[q[0]])
        e = Q.evaluation_index(Xt, int(q[0]), [4], ST["n_eval"])
        assert rec["s_e"] == wa.surrogate_predict(r, Xt[e]).tolist() and rec["rule"] == r["rule"]
