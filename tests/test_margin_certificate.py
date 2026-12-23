import numpy as np
import pytest

from scripts import margin_certificate as MC


def _phi_from_g(gs):
    """phi of shape (M, Q, 2) with |phi_0| - |phi_1| = g for each (context, query)."""
    g = np.asarray(gs, dtype=float)             # (M, Q)
    phi = np.zeros(g.shape + (2,))
    phi[..., 0] = np.where(g > 0, g, 0) + 5.0
    phi[..., 1] = np.where(g < 0, -g, 0) + 5.0
    return phi


def test_plug_in_bound_and_test_reversals_by_hand():
    g = np.array([1, 1, 1, 1, 2, -1, 1, 1, 0, 1])[:, None]
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    assert c["b"][0, 0] == pytest.approx(0.2 / (0.2 + 1.2 ** 2))
    assert c["f"][0, 0] == pytest.approx(1 / 5)          # the tie at m = 8 is not a reversal
    assert c["test_ties"][0, 0] == 1
    assert c["all_same"][0, 0] and not c["excluded"][0, 0]


def test_zero_mean_cells_are_excluded():
    g = np.array([1, -1, 1, -1, 0, 1, 1, 1, 1, 1])[:, None]
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    assert c["excluded"][0, 0] and c["f"][0, 0] == 0


def test_kendall_on_the_test_contexts_and_its_bound():
    g = np.array([1, 2, 1, 2, 1, 1, 1, 1, -1, -1])[:, None]
    phi = _phi_from_g(g)
    c = MC.cells(phi, MC.CAL, MC.TEST)
    k_hat, k = MC.kendall_pair(phi, c, MC.TEST)
    assert k[0] == pytest.approx(3 * 2 / 10)             # 3 positive, 2 negative test contexts
    p = min(c["b"][0, 0], 0.5)
    assert k_hat[0] == pytest.approx(2 * p * (1 - p))


def _pool(b, f, shapley="exact"):
    n = len(b)
    return {"b": np.asarray(b, float), "f": np.asarray(f, float), "all_same": np.ones(n, bool),
            "in_top": np.ones(n, bool), "k_hat": np.full(3, 0.2), "k": np.full(3, 0.1), "shapley": shapley,
            "nu": np.full(n, 6), "nu_all": np.full(n, 6), "f_all": np.asarray(f, float)}


def test_binning_by_the_plug_in_bound_rejects_even_where_cantelli_holds():
    # Measured 2026-11-18, before any real data: Gaussian g with Delta = sigma = 1, so the true
    # reversal probability 0.16 is below the Cantelli bound 0.5. Binning by b_hat from 5 contexts
    # gathers the cells whose variance was underestimated, and the lowest bin exceeds the
    # tolerance; the unbinned means do not. A1 as registered therefore tests the plug-in
    # estimator, not Theorem A.
    rng = np.random.default_rng(0)
    g = rng.normal(1.0, 1.0, size=(10, 20000))
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    b, f = c["b"].ravel(), c["f"].ravel()
    res = MC.evaluate({1: _pool(b, f)}, 5)
    assert not res["A1"]["holds"] and res["A1"]["datasets"][1]["max_excess"] > 2 * MC.TOLERANCE
    assert f.mean() < b.mean()


def test_kendall_bound_caps_p_at_one_half():
    g = np.array([1, -1, 1, -1, 2, 1, 1, 1, 1, 1])[:, None]     # b_hat > 1/2
    phi = _phi_from_g(g)
    c = MC.cells(phi, MC.CAL, MC.TEST)
    assert c["b"][0, 0] > 0.5
    k_hat, _ = MC.kendall_pair(phi, c, MC.TEST)
    assert k_hat[0] == pytest.approx(0.5)


def test_a1_fails_when_calibration_looks_certain_but_test_reverses():
    res = MC.evaluate({1: _pool(np.zeros(100), np.full(100, 0.4))}, 5)
    assert not res["A1"]["holds"] and res["A1"]["datasets"][1]["max_excess"] == pytest.approx(0.4)


def test_a4_compares_means():
    res = MC.evaluate({1: _pool(np.zeros(10), np.zeros(10))}, 5)
    assert res["A4"]["datasets"][1]["passes"]
    P = _pool(np.zeros(10), np.zeros(10)); P["k"] = np.full(3, 0.3)
    assert not MC.evaluate({1: P}, 5)["A4"]["datasets"][1]["passes"]


def test_collect_counts_excluded_cells_and_skips_explainer_chunks(monkeypatch):
    g = np.array([[1, 1], [-1, 1], [1, 1], [-1, 1], [0, 2], [1, 1], [1, 1], [1, 1], [1, 1], [1, 1]])
    phi = _phi_from_g(g)                                  # query 0 has Delta_hat = 0
    metas = {"size-0.50": {"kind": "size", "shapley": "exact"}, "explainer": {"kind": "explainer", "shapley": "exact"}}
    monkeypatch.setattr(MC, "discover", lambda root: [(37, 11, "size-0.50"), (37, 11, "explainer")])
    monkeypatch.setattr(MC, "read_chunk", lambda root, did, seed, cond: (metas[cond], []))
    monkeypatch.setattr(MC, "_context_explanations", lambda meta, records, where: (phi, None))
    monkeypatch.setattr(MC, "_where", lambda meta: "x")
    pooled, counts = MC.collect("r", MC.CAL, MC.TEST)
    first = counts[37].pop("first_level_by_condition")
    assert list(first) == ["size-0.50"] and first["size-0.50"]["cells"] == 2      # both cells, excluded one included
    assert counts[37] == {"chunks": 1, "cells": 1, "excluded": 1, "test_ties": 0, "queries": 2}
    assert pooled[37]["b"].size == 1


# ---- finite-sample certificate (Saw, Yang and Mo 1984, (2.5)) ----

from fractions import Fraction
import itertools
import math


def _nu_closed(delta, s2, n=5):
    """The closed form nu = ceil(V) - 1, capped at n + 1, in exact rationals."""
    if s2 == 0:
        return 1
    l2 = Fraction(delta) ** 2 / Fraction(s2)
    V = (n + 1) * (n * n - 1 + n * l2) / (n * n * l2)
    return min(math.ceil(V) - 1, n + 1)


def test_lambda_m_matches_the_n5_constants():
    assert [MC.lambda2(m, 5) for m in range(1, 6)] == pytest.approx([144 / (5 * (5 * m - 1)) for m in range(1, 6)])


def test_threshold_rule_equals_the_closed_form_off_equality():
    rng = np.random.default_rng(3)
    seen = 0
    for _ in range(4000):
        g = rng.normal(rng.normal(), rng.uniform(0.1, 2), size=5)
        d, s2 = g.mean(), g.var(ddof=1)
        lam = d * d / s2
        if any(abs(lam - MC.lambda2(m, 5)) < 1e-9 for m in range(1, 6)):
            continue
        seen += 1
        assert MC.finite_level(d, s2, 5) == _nu_closed(Fraction(d), Fraction(s2))
    assert seen > 3900


def test_exhaustive_count_never_exceeds_the_level():
    # For an exchangeable 6-vector the number of positions i with |z_i - mean(z_-i)| > lambda_m s_-i
    # is at most m; this is what makes P(certified at m and reversal) <= m/6. Exact rationals,
    # every vector in {-2..2}^6 (ties included).
    lam2 = [None] + [Fraction(144, 5 * (5 * m - 1)) for m in range(1, 6)]
    worst = [0] * 6
    for z in itertools.product(range(-2, 3), repeat=6):
        cnt = [0] * 6
        for i in range(6):
            o = [Fraction(v) for j, v in enumerate(z) if j != i]
            d = sum(o) / 5
            s2 = sum((v - d) ** 2 for v in o) / 4
            for m in range(1, 6):
                cnt[m] += (z[i] - d) ** 2 > lam2[m] * s2
        worst = [max(a, b) for a, b in zip(worst, cnt)]
    assert all(worst[m] <= m for m in range(1, 6)) and worst[1] == 1


def test_finite_level_edge_cases():
    assert MC.finite_level(0.3, 0.0, 5) == 1          # s = 0, Delta != 0: 1/6
    assert MC.finite_level(0.0, 0.0, 5) == 6          # Delta = 0: bound 1
    assert MC.finite_level(0.0, 1.0, 5) == 6
    l1 = MC.lambda2(1, 5)
    assert MC.finite_level(math.sqrt(l1) * 1.000001, 1.0, 5) == 1
    assert MC.finite_level(math.sqrt(l1), 1.0, 5) == 2              # equality never certifies
    assert MC.finite_level(math.sqrt(l1) * 0.999999, 1.0, 5) == 2


def test_finite_bound_is_never_below_the_rank_bound():
    rng = np.random.default_rng(4)
    for gen in (lambda: rng.normal(size=(10, 500)), lambda: rng.integers(-2, 3, size=(10, 500)).astype(float),
                lambda: rng.choice([-1.0, 1.0], size=(10, 500), p=[1 / 6, 5 / 6])):
        c = MC.cells(_phi_from_g(gen()), MC.CAL, MC.TEST)
        keep = ~c["excluded"]
        assert keep.sum() > 0 and np.all(c["nu"][keep] >= c["k_rank"][keep] + 1)


def _joint(g):
    phi = _phi_from_g(g)
    c = MC.cells(phi, MC.CAL, MC.TEST)
    P = {"nu_all": c["nu"].ravel(), "f_all": c["f"].ravel()}
    return MC.a3_joint(P, 5), c


@pytest.mark.parametrize("name", ["two_point", "coin", "gauss"])
def test_joint_rate_stays_below_the_level_on_synthetic_data(name):
    rng = np.random.default_rng(5)
    g = {"two_point": rng.choice([-1.0, 1.0], size=(10, 40000), p=[1 / 6, 5 / 6]),
         "coin": rng.choice([-1.0, 1.0], size=(10, 40000)),
         "gauss": rng.normal(1.0, 1.0, size=(10, 40000))}[name]
    res, c = _joint(g)
    for v in res.values():
        assert v["J"] <= v["eps"] + 0.01, (name, v)
    if name == "coin":
        # A property of the certificate, not a defect: conditionally on being certified, a fair coin
        # still reverses half the time; only the joint rate is guaranteed.
        cert = c["nu"].ravel() <= 1
        assert c["f"].ravel()[cert].mean() == pytest.approx(0.5, abs=0.02)


def test_plug_in_bound_has_no_finite_sample_guarantee():
    # g = +-1 with probabilities 5/6, 1/6: P(reversal and b_hat = 0) is about 0.067 > 0.
    rng = np.random.default_rng(6)
    c = MC.cells(_phi_from_g(rng.choice([-1.0, 1.0], size=(10, 60000), p=[1 / 6, 5 / 6])), MC.CAL, MC.TEST)
    joint = np.mean((c["b"].ravel() == 0) * c["f"].ravel())
    assert joint == pytest.approx((5 / 6) ** 5 / 6 + (1 / 6) ** 5 * 5 / 6, abs=0.004)


def test_beta_iid():
    assert MC.beta_iid(5) == pytest.approx(0.06709, abs=1e-4)


def test_collect_stops_when_the_rank_bound_is_broken(monkeypatch):
    g = np.array([[1, 1]] * 10, float)
    phi = _phi_from_g(g)
    monkeypatch.setattr(MC, "discover", lambda root: [(37, 11, "size-0.50")])
    monkeypatch.setattr(MC, "read_chunk", lambda root, did, seed, cond: ({"kind": "size", "shapley": "exact"}, []))
    monkeypatch.setattr(MC, "_context_explanations", lambda meta, records, where: (phi, None))
    monkeypatch.setattr(MC, "_where", lambda meta: "x")
    real = MC.cells
    monkeypatch.setattr(MC, "cells", lambda *a: {**real(*a), "k_rank": np.full((2, 1), 3)})
    with pytest.raises(MC.ChunkError):
        MC.collect("r", MC.CAL, MC.TEST)


def test_tool_joint_count_on_every_integer_vector():
    # The tool's own certificate on every z in {-2..2}^6, each position in turn the test context:
    # positions certified at level m AND reversed must number at most m.
    zs = np.array(list(itertools.product(range(-2, 3), repeat=6)), float)          # (V, 6)
    worst = 0
    for i in range(6):
        cal = [j for j in range(6) if j != i]
        o = zs[:, cal]
        d, s2 = o.mean(1), o.var(1, ddof=1)
        nu = MC.finite_level(d, s2, 5)
        rev = zs[:, i] * d < 0
        if i == 0:
            hits = np.zeros((zs.shape[0], 6), int)
        for m in range(1, 6):
            hits[:, m] += (nu <= m) & rev
    for m in range(1, 6):
        worst = max(worst, int((hits[:, m] > m).sum()))
    assert worst == 0


def test_rank_count_includes_calibration_ties_by_hand():
    g = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1], float)[:, None]   # Delta_hat 0.8, s^2 0.2
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    assert c["k_rank"][0, 0] == 1                                    # the tie counts: g * Delta_hat <= 0
    assert c["nu"][0, 0] == 3       # lambda_hat^2 = 3.2 = lambda_2^2 exactly: equality does not certify at 2/6


def test_a3_rule_passes_and_fails_on_the_tolerance():
    ok = _pool(np.zeros(10), np.zeros(10)); ok["nu_all"] = np.ones(10, int); ok["f_all"] = np.full(10, 1 / 6 + 0.019)
    bad = dict(ok); bad["f_all"] = np.full(10, 1 / 6 + 0.021)
    assert MC.evaluate({1: ok}, 5)["A3"]["holds"]
    res = MC.evaluate({1: ok, 2: bad}, 5)["A3"]
    assert not res["holds"] and res["passed"] == "1/2" and not res["datasets"][2]["levels"]["1/6"]["passes"]


# ---- sign certificates (i.i.d. and rank), dominance, Kendall ----

def test_sign_constants():
    assert [MC.beta_nk(5, k) for k in range(3)] == pytest.approx([0.067088, 0.1875, 0.5], abs=2e-6)
    assert [MC.gamma_nk(5, k) for k in range(3)] == pytest.approx([0.113320, 0.243432, 0.5], abs=2e-6)
    assert MC.gamma_nk(5, 0) == pytest.approx(2 * MC.beta_nk(6, 0), abs=1e-6)
    assert [MC.beta_nk(10, k) for k in range(5)] == pytest.approx([0.0350, 0.0817, 0.1361, 0.2023, 0.3770], abs=1e-4)
    for n in range(2, 12):
        for k in range(0, (n + 1) // 2):
            if k < (n - 1) / 2:
                assert MC.beta_nk(n, k) < (k + 1) / (n + 1)


def test_sign_certificate_mapping():
    K = np.array([0, 1, 2, 3, 0]); ex = np.array([False, False, False, False, True])
    b_iid, b_rank = MC.sign_certificates(K, ex, 5)
    assert b_iid == pytest.approx([MC.beta_nk(5, 0), MC.beta_nk(5, 1), 0.5, 1, 1])
    assert b_rank == pytest.approx([1 / 6, 2 / 6, 1, 1, 1])     # rank invalid at K = 2 for n = 5


def _exact_joint(values, probs, cert_key, eps):
    """Exact P(flip and cert <= eps) for i.i.d. g on `values`, via every 6-tuple; the test context
    is repeated so that f is the flip indicator of the sixth value."""
    tuples = np.array(list(itertools.product(range(len(values)), repeat=6)))
    v = np.asarray(values, float)[tuples]                                  # (T, 6)
    g = np.vstack([v[:, :5].T, np.repeat(v[:, 5][None], 5, axis=0)])       # (10, T)
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    w = np.prod(np.asarray(probs)[tuples], axis=1)
    return float(np.sum(w * (c[cert_key][:, 0] <= eps + 1e-12) * c["f"][:, 0]))


def test_iid_certificate_holds_exactly_and_is_tight():
    rng = np.random.default_rng(7)
    for _ in range(12):
        values = [-1.0, 0.0, 0.4, 1.0]
        probs = rng.dirichlet(np.full(4, 0.6))
        for eps in MC.sign_levels(5):
            assert _exact_joint(values, probs, "b_iid", eps) <= eps + 1e-12
    t = np.linspace(0, 1, 200001)
    t_star = t[np.argmax(t * (1 - t) ** 5 + t ** 5 * (1 - t))]
    assert _exact_joint([-1.0, 1.0], [t_star, 1 - t_star], "b_iid", MC.beta_nk(5, 0)) == pytest.approx(MC.beta_nk(5, 0), abs=1e-9)


def test_rank_certificate_counterexample_is_not_certified():
    # Uniform arrangement of three +1 and three -1: exchangeable, every calibration sample has K = 2,
    # and the sixth context always flips. A rank level of 1/2 at K = 2 would be wrong.
    perms = np.array(sorted(set(itertools.permutations([1, 1, 1, -1, -1, -1]))), float)
    g = np.vstack([perms[:, :5].T, np.repeat(perms[:, 5][None], 5, axis=0)])
    c = MC.cells(_phi_from_g(g), MC.CAL, MC.TEST)
    assert np.all(c["k_rank"] == 2) and np.all(c["f"] == 1) and np.all(c["b_rank"] == 1)


def test_dominance_holds_on_random_samples():
    rng = np.random.default_rng(8)
    for gen in (lambda: rng.normal(0.3, 1, size=(10, 3000)), lambda: rng.integers(-2, 3, size=(10, 3000)).astype(float)):
        c = MC.cells(_phi_from_g(gen()), MC.CAL, MC.TEST)
        b_fin = c["nu"] / 6
        assert np.all(c["b_iid"] <= c["b_rank"])
        assert np.all(c["b_iid"][b_fin <= 0.5] <= b_fin[b_fin <= 0.5])
        assert (b_fin <= 0.5).sum() > 100


def test_collect_stops_when_dominance_is_broken(monkeypatch):
    phi = _phi_from_g(np.array([[1, 1]] * 10, float))
    monkeypatch.setattr(MC, "discover", lambda root: [(37, 11, "size-0.50")])
    monkeypatch.setattr(MC, "read_chunk", lambda root, did, seed, cond: ({"kind": "size", "shapley": "exact"}, []))
    monkeypatch.setattr(MC, "_context_explanations", lambda meta, records, where: (phi, None))
    monkeypatch.setattr(MC, "_where", lambda meta: "x")
    real = MC.cells
    monkeypatch.setattr(MC, "cells", lambda *a: {**real(*a), "b_iid": np.full((2, 1), 0.9)})
    with pytest.raises(MC.ChunkError, match="dominance"):
        MC.collect("r", MC.CAL, MC.TEST)


def test_kendall_bound_holds_on_iid_data_and_fails_when_violated(monkeypatch):
    rng = np.random.default_rng(9)
    phi = rng.normal(size=(10, 40, 4)) * np.array([1.0, 0.8, 0.5, 0.2])
    monkeypatch.setattr(MC, "discover", lambda root: [(37, 11, "size-0.50")])
    monkeypatch.setattr(MC, "read_chunk", lambda root, did, seed, cond: ({"kind": "size", "shapley": "exact"}, []))
    monkeypatch.setattr(MC, "_context_explanations", lambda meta, records, where: (phi, None))
    monkeypatch.setattr(MC, "_where", lambda meta: "x")
    pooled, _ = MC.collect("r", MC.CAL, MC.TEST)
    res = MC.a5_kendall(pooled[37])
    assert all(v["passes"] for v in res.values())
    P = dict(pooled[37]); P["kendall_bound"] = {k: np.zeros_like(v) for k, v in P["kendall_bound"].items()}
    assert not any(v["passes"] for v in MC.a5_kendall(P).values())
    # by hand: one query, all pairs certified at k = 0 -> bound is gamma_{5,0}
    g_all = np.ones((10, 1, 3)) * np.array([3.0, 2.0, 1.0])
    c = MC.cells(g_all, MC.CAL, MC.TEST)
    assert np.all(c["k_rank"] == 0)


def test_a3_sign_counts_cells_at_the_level_by_hand():
    b0 = MC.beta_nk(5, 0)
    P = {"b_iid_all": np.array([b0, b0, 0.1875, 1.0]), "b_rank_all": np.array([1 / 6, 1 / 6, 2 / 6, 1.0]),
         "f_all": np.array([0.2, 0.0, 0.4, 1.0]), "nu_all": np.array([1, 1, 2, 6])}
    res = MC.a3_sign(P, 5)
    row = res["iid"]["levels"][f"{b0:.4f}"]
    assert row["certified"] == 2 and row["J"] == pytest.approx(0.2 / 4)
    assert res["rank"]["levels"][f"{1 / 6:.4f}"]["certified"] == 2
    assert "0.5000" not in res["rank"]["levels"]
    assert res["certified_share_fin_vs_iid"][f"{1 / 6:.4f}"] == {"fin": 0.5, "iid": 0.5}
