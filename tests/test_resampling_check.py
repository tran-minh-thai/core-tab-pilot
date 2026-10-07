"""The bootstrap-versus-half-sample check: its sampling arms, its decision rule, its guards."""
from __future__ import annotations
import json

import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression

import scripts.resampling_check as RC
from src.context import resample_context
from src.metrics import kendalls_w
from src.data import split_and_scale
from src.models import SklearnContextModel


@pytest.mark.parametrize("lo, hi, ib, isub, expected", [
    (-0.03, 0.04, 0.2, 0.2, "equivalent"),
    (-0.05, 0.05, 0.2, 0.2, "equivalent"),                 # the margin itself is inside
    (-0.0501, 0.01, 0.2, 0.2, "inconclusive"),
    (-0.12, -0.06, 0.3, 0.2, "bootstrap less stable"),
    (-0.08, -0.01, 0.3, 0.2, "bootstrap less stable"),     # CI excludes 0 but not inside the margin
    (0.01, 0.09, 0.1, 0.2, "bootstrap more stable"),
    (-0.2, 0.2, 0.2, 0.2, "inconclusive"),
    (-0.001, 0.001, 0.01, 0.019, "not testable: rankings are (almost) identical in both arms"),
    (float("nan"), float("nan"), 0.2, 0.2, "inconclusive: no interval (fewer than two usable seeds)"),
])
def test_verdict_rule(lo, hi, ib, isub, expected):
    assert RC.verdict(lo, hi, ib, isub) == expected


def test_arms_draw_what_they_claim():
    X, y = make_classification(n_samples=400, n_features=4, weights=[0.7], random_state=0)
    rng = np.random.default_rng(0)
    for arm, (frac, boot) in RC.ARMS.items():
        dist, mult, sizes = [], [], []
        for _ in range(50):
            _, _, idx = resample_context(X, y, frac, rng, stratified=True, bootstrap=boot,
                                         return_index=True)
            c = np.bincount(idx, minlength=len(X))
            dist.append((c > 0).sum() / len(idx)); mult.append(c.max()); sizes.append(len(idx))
        if boot:
            assert set(sizes) == {400} and 0.60 < np.mean(dist) < 0.67 and max(mult) >= 3, arm
        else:
            assert set(sizes) == {200} and min(dist) == 1.0 and max(mult) == 1, arm


def test_return_index_does_not_change_the_draw():
    X, y = make_classification(n_samples=100, n_features=3, n_informative=2, n_redundant=0,
                               random_state=1)
    a = resample_context(X, y, 0.5, np.random.default_rng(7), bootstrap=False)
    b = resample_context(X, y, 0.5, np.random.default_rng(7), bootstrap=False, return_index=True)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert np.array_equal(X[b[2]], b[0])


def test_spearman_and_kendall_satisfy_the_identity_without_ties():
    """1 - W = (M - 1) / M * (1 - mean pairwise Spearman): two independent implementations."""
    rng = np.random.default_rng(3)
    checked = 0
    for M in (2, 3, 10):
        for d in (4, 8):
            attrs = rng.normal(size=(M, d))                # continuous: no ties
            lhs = 1 - kendalls_w(attrs)
            rhs = (M - 1) / M * (1 - RC.mean_pairwise_spearman(attrs))
            assert abs(lhs - rhs) < 1e-12, (M, d)
            checked += 1
    assert checked == 6


def _data():
    X1, y1 = make_classification(n_samples=240, n_features=5, n_informative=3, n_redundant=0,
                                 weights=[0.65], random_state=0)
    X2, y2 = make_classification(n_samples=200, n_features=3, n_informative=2, n_redundant=0,
                                 random_state=1)
    return {1: ("synthetic-a", X1, y1), 2: ("synthetic-b", X2, y2)}


def _loader(data):
    """Datasets and a loader with the RQ1 loader's interface, over raw synthetic tables."""
    def load(did, seed):
        name, X, y = data[did]
        Xtr, Xte, ytr, yte = split_and_scale(X, y, test_size=0.3, seed=seed, standardize=True)
        return f"sha-{did}", Xtr, ytr, Xte, []
    return {did: name for did, (name, _, _) in data.items()}, load


def _setup():
    return _loader(_data())


def _model(estimator=lambda: LogisticRegression(max_iter=1000)):
    return lambda categorical: SklearnContextModel(estimator)


def test_end_to_end_records_and_denominators(tmp_path):
    seeds, nq, M = [1, 2, 3], 5, 4
    s = RC.run_check(*_setup(), _model(), seeds, nq, M, str(tmp_path), "t")
    q = [json.loads(l) for l in open(tmp_path / "t_queries.jsonl")]
    c = [json.loads(l) for l in open(tmp_path / "t_contexts.jsonl")]
    assert len(q) == 2 * len(seeds) * 2 * nq and len(c) == 2 * len(seeds) * 2 * M
    for did, d in ((1, 5), (2, 3)):
        r = s["datasets"][str(did)]
        assert r["seeds_total"] == 3 and r["seeds_used"] == 3 and r["d"] == d
        for ps in r["per_seed"]:
            assert ps["n_query_pairs_used"] == nq
            assert 0.55 < ps["boot_distinct_fraction"] < 0.72 and ps["sub_distinct_fraction"] == 1.0
        rows = [x for x in q if x["dataset_id"] == did]
        assert all(np.shape(x["phi"]) == (M, d) and 0 <= x["W"] <= 1 for x in rows)
        for seed in seeds:                                 # the two arms explain the same queries
            idx = {a: [x["query_test_index"] for x in rows if x["seed"] == seed and x["arm"] == a]
                   for a in RC.ARMS}
            assert idx["bootstrap_full"] == idx["subsample_half"] and len(set(idx["bootstrap_full"])) == nq
    assert s["batch_vs_single_maxdiff"] is not None and s["batch_vs_single_maxdiff"] <= 1e-12


def test_refuses_to_overwrite_a_finished_run_only(tmp_path, capsys):
    RC.run_check(*_setup(), _model(), [1, 2], 3, 2, str(tmp_path), "t")
    with pytest.raises(SystemExit, match="refusing to overwrite the finished run"):
        RC.run_check(*_setup(), _model(), [1, 2], 3, 2, str(tmp_path), "t")
    RC.run_check(*_setup(), _model(), [1, 2], 3, 2, str(tmp_path), "t", overwrite=True)
    # an interrupted run leaves records but no summary: repeating the command replaces them
    (tmp_path / "t_summary.json").unlink()
    (tmp_path / "t_queries.jsonl").write_text("partial\n")
    capsys.readouterr()
    RC.run_check(*_setup(), _model(), [1, 2], 3, 2, str(tmp_path), "t")
    assert "replacing the records of an interrupted run" in capsys.readouterr().out
    assert "partial" not in (tmp_path / "t_queries.jsonl").read_text()


def test_efficiency_guard_fires_on_wrong_shapley_values(tmp_path, monkeypatch):
    real = RC.shapley_from_game_values
    monkeypatch.setattr(RC, "shapley_from_game_values", lambda v, d: real(v, d) * 1.01)
    with pytest.raises(SystemExit, match="efficiency"):
        RC.run_check(*_setup(), _model(), [1], 3, 2, str(tmp_path), "t")


def test_batch_guard_fires_when_rows_depend_on_the_batch(tmp_path):
    class BatchDependent(LogisticRegression):
        def predict_proba(self, X):
            p = super().predict_proba(X)
            shift = 1e-3 * (len(X) > 1)
            return np.clip(p + np.array([-shift, shift]), 0, 1)

    with pytest.raises(SystemExit, match="batch vs one-by-one"):
        RC.run_check(*_setup(), _model(lambda: BatchDependent(max_iter=1000)), [1], 3, 2, str(tmp_path), "t")


def test_exact_values_refused_above_the_dimension_limit(tmp_path):
    X, y = make_classification(n_samples=120, n_features=RC.MAX_EXACT_D + 1, random_state=0)
    with pytest.raises(SystemExit, match="exact Shapley values infeasible"):
        RC.run_check(*_loader({9: ("wide", X, y)}), _model(), [1], 2, 2, str(tmp_path), "t")


def test_summary_records_the_table_checksum(tmp_path):
    s = RC.run_check(*_setup(), _model(), [1, 2], 3, 2, str(tmp_path), "t")
    assert s["datasets"]["1"]["table_sha256"] == ["sha-1"] and s["datasets"]["2"]["table_sha256"] == ["sha-2"]


def test_main_uses_the_rq1_loader_and_the_measurement_gpu(tmp_path, monkeypatch):
    import config as C
    import scripts.run_rq1 as RQ
    calls = []
    datasets, load = _setup()
    fake = {37: ("diabetes", *_data()[1][1:]), 1464: ("blood", *_data()[2][1:])}
    def make_loader(locked):
        assert {37, 1464} <= set(locked)                       # the locked list is what gets passed
        _, raw = _loader(fake)
        return lambda did, seed: (calls.append((did, seed)), raw(did, seed))[1]
    monkeypatch.setattr(RQ, "make_loader", make_loader)
    monkeypatch.setattr(RC, "SEEDS", [11]); monkeypatch.setattr(RC, "N_QUERIES", 3); monkeypatch.setattr(RC, "M_CONTEXTS", 2)
    monkeypatch.setattr(C, "RESULTS_DIR", str(tmp_path / "probe")); monkeypatch.setattr(C, "RQ1_RESULTS_DIR", str(tmp_path / "rep"))
    monkeypatch.setattr(RQ, "current_gpu", lambda: "")
    with pytest.raises(SystemExit, match="measurement GPU"):
        RC.main([])                                             # TabPFN into results/ needs the T4
    assert calls == []
    RC.main(["--model", "sklearn"])                             # a stand-in goes to the probe tree
    assert sorted(calls) == [(37, 11), (1464, 11)]
    assert (tmp_path / "probe" / f"{RC.out_label('sklearn')}_summary.json").exists()
    assert not (tmp_path / "rep").exists()


def test_categorical_columns_reach_the_model_and_the_baseline(tmp_path, monkeypatch):
    seen = {"factory": [], "rows": []}
    real_rows = RC.coalition_rows
    monkeypatch.setattr(RC, "coalition_rows", lambda bg, q, cat=None: (seen["rows"].append(cat), real_rows(bg, q, cat))[1])
    datasets, load = _setup()
    def load_cat(did, seed):
        sha, Xtr, ytr, Xte, _ = load(did, seed)
        Xtr, Xte = Xtr.copy(), Xte.copy()
        Xtr[:, 0] = np.round(np.clip(Xtr[:, 0], -1, 1)); Xte[:, 0] = np.round(np.clip(Xte[:, 0], -1, 1))
        return sha, Xtr, ytr, Xte, [0]
    factory = _model()
    RC.run_check(datasets, load_cat, lambda cat: (seen["factory"].append(cat), factory(cat))[1], [1], 3, 2, str(tmp_path), "t")
    assert seen["factory"] and all(c == [0] for c in seen["factory"])
    assert seen["rows"] and all(c == [0] for c in seen["rows"])


def test_main_writes_the_reportable_tree_on_the_measurement_gpu(tmp_path, monkeypatch):
    import config as C
    import scripts.run_rq1 as RQ
    fake = {37: ("diabetes", *_data()[1][1:]), 1464: ("blood", *_data()[2][1:])}
    monkeypatch.setattr(RQ, "make_loader", lambda locked: _loader(fake)[1])
    monkeypatch.setattr(RQ, "factories", lambda model, fingerprint=True: (_model(), None))      # no TabPFN fit here
    monkeypatch.setattr(C, "RQ1_MEASUREMENT_GPU", "NVIDIA GeForce RTX 5060 Ti")       # a declared name, for the test
    monkeypatch.setattr(RQ, "current_gpu", lambda: C.RQ1_MEASUREMENT_GPU)
    monkeypatch.setattr(RC, "SEEDS", [11]); monkeypatch.setattr(RC, "N_QUERIES", 3); monkeypatch.setattr(RC, "M_CONTEXTS", 2)
    monkeypatch.setattr(C, "RESULTS_DIR", str(tmp_path / "probe")); monkeypatch.setattr(C, "RQ1_RESULTS_DIR", str(tmp_path / "rep"))
    RC.main([])
    assert (tmp_path / "rep" / f"{RC.out_label()}_summary.json").exists()
    assert (tmp_path / "rep" / f"run_meta_{RC.out_label()}.json").exists() and not (tmp_path / "probe").exists()


def test_no_fingerprint_label():
    assert RC.out_label() == "resampling_check_M10_nq20_s20" and RC.out_label(fingerprint=False).endswith("_nofp")
    assert RC.out_label("sklearn", False) == "resampling_check_M10_nq20_s20_sklearn_nofp"


def test_main_without_the_fingerprint_writes_its_own_files(tmp_path, monkeypatch):
    import config as C
    import scripts.run_rq1 as RQ
    seen = {}
    fake = {37: ("diabetes", *_data()[1][1:]), 1464: ("blood", *_data()[2][1:])}
    monkeypatch.setattr(RQ, "make_loader", lambda locked: _loader(fake)[1])
    def factories(model, fingerprint=True):
        seen["fingerprint"] = fingerprint
        return (_model(), None)
    monkeypatch.setattr(RQ, "factories", factories)
    monkeypatch.setattr(RC, "SEEDS", [11]); monkeypatch.setattr(RC, "N_QUERIES", 3); monkeypatch.setattr(RC, "M_CONTEXTS", 2)
    monkeypatch.setattr(C, "RESULTS_DIR", str(tmp_path / "probe")); monkeypatch.setattr(C, "RQ1_RESULTS_DIR", str(tmp_path / "rep"))
    RC.main(["--model", "sklearn", "--no-fingerprint"])
    assert seen["fingerprint"] is False
    assert (tmp_path / "probe" / f"{RC.out_label('sklearn', False)}_summary.json").exists()
    assert not (tmp_path / "probe" / f"{RC.out_label('sklearn')}_summary.json").exists()
