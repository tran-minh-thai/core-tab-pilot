"""The duplication check: its decision rule, and its verdict on models whose answer is known.
Gaussian naive Bayes is a function of the empirical distribution of its training rows (class
shares, means, variances), so repeating every row changes nothing; L2-regularised logistic
regression is not (its penalty does not grow with the number of rows); a constant model cannot
show any difference, so nothing can be tested with it."""
from __future__ import annotations
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from scripts.duplication_check import (DISCRIMINATION_RATIO, INVARIANCE_RATIO, check_dataset, fit_and_explain,
                                       variants, verdict)
from src.models import SklearnContextModel


def _data(d=4, seed=0):
    X, y = make_classification(n_samples=400, n_features=d, n_informative=min(d, 3), n_redundant=0,
                               random_state=seed)
    return X[:300], y[:300], X[300:330]


def _run(estimator, exact, d=4):
    X_pool, y_pool, Xq = _data(d)
    return check_dataset(X_pool, y_pool, Xq, [], seed=11, did=1, exact=exact,
                         model_factory=lambda cat: SklearnContextModel(estimator))


@pytest.mark.parametrize("exact", [True, False])
def test_a_distribution_model_is_invariant(exact):
    r = _run(GaussianNB, exact)
    assert r["status"] == "invariant" and r["decided_on"] == ("phi" if exact else "prob")
    q = r[r["decided_on"]]
    assert q["ratios"]["doubled"] <= INVARIANCE_RATIO and q["ratios"]["half_doubled"] >= DISCRIMINATION_RATIO
    if exact:
        assert r["phi"]["stats"]["doubled"]["queries_with_another_ranking"] == 0


@pytest.mark.parametrize("exact", [True, False])
def test_a_model_that_counts_rows_is_not_invariant(exact):
    r = _run(lambda: LogisticRegression(C=0.01, max_iter=1000), exact)
    assert r["status"] == "NOT invariant"
    assert r[r["decided_on"]]["ratios"]["doubled"] > INVARIANCE_RATIO
    assert r[r["decided_on"]]["ratios"]["permuted"] <= INVARIANCE_RATIO      # order still does not matter


def test_a_constant_model_tests_nothing():
    r = _run(lambda: DummyClassifier(strategy="prior"), exact=False)
    assert r["status"] == "UNTESTED"


def test_variants_keep_or_change_the_rows_as_named():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(9, 2)); y = np.arange(9) % 2
    v = variants(X, y, X[:3], y[:3], np.random.default_rng(1))
    key = lambda A: sorted(map(tuple, A.round(12)))
    assert key(v["permuted"][0]) == key(X)
    assert key(v["doubled"][0]) == sorted(key(X) * 2) and len(v["doubled"][1]) == 18
    assert len(v["half_doubled"][0]) == 9 + 4 and set(key(v["half_doubled"][0])) == set(key(X))


def test_decision_rule_boundaries():
    s = lambda perm, dbl, half, other: {"permuted": {"max": perm, "median": 0}, "doubled": {"max": dbl, "median": 0},
                                        "half_doubled": {"max": 0, "median": half}, "other": {"max": 0, "median": other}}
    assert verdict(s(0.01, 0.01, 0.1, 1.0))["status"] == "invariant"          # both bounds inclusive
    assert verdict(s(0.0, 0.0101, 0.5, 1.0))["status"] == "NOT invariant"
    assert verdict(s(0.02, 0.0, 0.5, 1.0))["status"] == "NOT invariant"
    assert verdict(s(0.0, 0.0, 0.0999, 1.0))["status"] == "UNTESTED"           # cannot see a change
    assert verdict(s(0.0, 0.0, 0.5, 0.0))["status"] == "UNTESTED"              # no reference effect


def test_each_context_is_explained_with_its_own_baseline():
    from src import rq1 as R
    X_pool, y_pool, Xq = _data()
    model = lambda cat: SklearnContextModel(lambda: LogisticRegression(max_iter=1000))
    fits = {"a": (X_pool[:150], y_pool[:150]), "b": (X_pool[150:], y_pool[150:])}
    prob, phi, resolved = fit_and_explain(fits, Xq, [], model, exact=True)
    assert resolved == {"a": None, "b": None}                 # a stand-in has no TabPFN config
    for name, (X, y) in fits.items():
        est = LogisticRegression(max_iter=1000).fit(X, y)
        base = X.mean(axis=0)                                   # numeric columns: the context mean
        assert np.allclose(phi[name], R._exact_phi(est, base, Xq)[0], atol=1e-12)
        assert np.allclose(prob[name], est.predict_proba(Xq)[:, 1], atol=1e-12)


def test_resolved_config_is_json_safe_and_complete():
    import dataclasses
    from types import SimpleNamespace
    from scripts.tabpfn_config import resolved_config

    @dataclasses.dataclass
    class Cfg:
        FINGERPRINT_FEATURE: bool = False
        ENABLE_GPU_PREPROCESSING: bool = True
        PREPROCESS_TRANSFORMS: tuple = (object(),)
    got = resolved_config(SimpleNamespace(inference_config_=Cfg()))
    assert got["FINGERPRINT_FEATURE"] is False and got["ENABLE_GPU_PREPROCESSING"] is True
    assert isinstance(got["PREPROCESS_TRANSFORMS"][0], str)                    # non-JSON values as text


def test_no_fingerprint_writes_its_own_file(tmp_path, monkeypatch):
    import json
    import config as C
    import scripts.run_rq1 as RQ
    from scripts import duplication_check as D
    seen = {}
    def factories(model, fingerprint=True):
        seen["fingerprint"] = fingerprint
        return (lambda cat: SklearnContextModel(GaussianNB), None)
    def make_loader(locked):
        X_pool, y_pool, Xq = _data()
        return lambda did, seed: ("sha", X_pool, y_pool, np.vstack([Xq, Xq]), [])
    monkeypatch.setattr(RQ, "factories", factories); monkeypatch.setattr(RQ, "make_loader", make_loader)
    monkeypatch.setattr(C, "RESULTS_DIR", str(tmp_path))
    D.main(["--no-fingerprint", "--datasets", "37", "--n-queries", "5"])
    assert seen["fingerprint"] is False
    r = json.load(open(tmp_path / "duplication_check_nofp.json"))
    assert r["fingerprint"] is False and (tmp_path / "run_meta_duplication_check_nofp.json").exists()
    assert not (tmp_path / "duplication_check.json").exists()


def test_output_labels():
    from scripts.duplication_check import out_label
    assert out_label(11) == "duplication_check" and out_label(11, fingerprint=False) == "duplication_check_nofp"
    assert out_label(22, reportable=True) == "duplication_check_s22"
    assert out_label(33, fingerprint=False, reportable=True) == "duplication_check_s33_nofp"


def test_reportable_check_needs_the_measurement_gpu(monkeypatch):
    import scripts.run_rq1 as RQ
    from scripts import duplication_check as D
    monkeypatch.setattr(RQ, "current_gpu", lambda: "")
    with pytest.raises(SystemExit, match="measurement GPU"):
        D.main(["--reportable", "--seed", "22"])
