"""The registered RQ1 decision rules, on synthetic rows whose answer is known, and Page's statistic
recomputed by hand from the within-dataset ranks."""
from __future__ import annotations
import numpy as np
import pytest
from scipy.stats import rankdata

from src import rq1_hypotheses as H

SIZES, FRACS = ["size-0.25", "size-0.50", "size-0.80"], (0.25, 0.5, 0.8)
RATIOS, REF = ["ratio-0.50x", "ratio-0.25x"], "size-0.50"
X = lambda f: (1 - f) / f


def rows_from(values: dict, seeds=(1, 2, 3), queries=3, exact=(), extra=None):
    """values[(dataset, condition)] = instability; the other measures follow from it."""
    out = []
    for (d, c), inst in values.items():
        for s in seeds:
            for q in range(queries):
                r = {"dataset_id": d, "seed": s, "condition": c, "query": q,
                     "shapley": "exact" if d in exact else "approximate",
                     "W": 1 - inst, "instability": inst, "rho_bar": 1 - inst, "kendall_distance": inst / 2,
                     "rho_bar_same_label": 1 - inst, "flip_rate": 0.0}
                r.update((extra or {}).get((d, c), {}))
                out.append(r)
    return out


def trend_values(ids, sign=1.0):
    v = {}
    for i, d in enumerate(ids):
        base = 0.2 + 0.01 * i
        for j, c in enumerate(reversed(SIZES)):
            v[(d, c)] = base + sign * 0.1 * j
        for j, c in enumerate(RATIOS):
            v[(d, c)] = v[(d, REF)] + sign * 0.05 * (j + 1)
    return v


def test_page_statistic_matches_the_ranks_by_hand():
    rng = np.random.default_rng(0)
    vals = {(d, c): float(rng.uniform(0.1, 0.6)) for d in range(1, 10) for c in SIZES + RATIOS}
    res = H.evaluate(rows_from(vals), SIZES, FRACS, RATIOS, REF)
    data = np.array([[vals[(d, c)] for c in reversed(SIZES)] for d in range(1, 10)])
    ranks = np.vstack([rankdata(row) for row in data]).sum(axis=0)
    assert res["H1"]["L"] == pytest.approx(float(np.dot(np.arange(1, 4), ranks)))
    assert res["H1"]["n_blocks"] == 9


def test_trends_supported_and_refuted():
    ids = list(range(1, 10))
    up = H.evaluate(rows_from(trend_values(ids)), SIZES, FRACS, RATIOS, REF)
    assert up["H1"]["supported"] and up["H2"]["supported"] and up["H1"]["datasets_in_order"] == "9/9"
    assert up["H1"]["seeds_in_order"]["1"] == "3/3" and up["H1"]["p_holm"] >= up["H1"]["p"]
    down = H.evaluate(rows_from(trend_values(ids, sign=-1.0)), SIZES, FRACS, RATIOS, REF)
    assert not down["H1"]["supported"] and not down["H2"]["supported"] and down["H1"]["datasets_in_order"] == "0/9"


def test_holm():
    assert H.holm({"a": 0.01, "b": 0.04}) == pytest.approx({"a": 0.02, "b": 0.04})
    assert H.holm({"a": 0.03, "b": 0.02}) == pytest.approx({"a": 0.04, "b": 0.04})   # monotone
    assert H.holm({"a": 0.6, "b": 0.7}) == pytest.approx({"a": 1.0, "b": 1.0})        # capped


def test_decomposition_share_must_exceed_the_bound_in_every_cell():
    vals = trend_values([1, 2])
    ok = {(d, REF): {"share_model": 0.9} for d in (1, 2)}
    assert H.evaluate(rows_from(vals, exact=(1, 2), extra=ok), SIZES, FRACS, RATIOS, REF)["H3"]["supported"]
    edge = {**ok, (2, REF): {"share_model": H.SHARE_MIN}}                        # equal is not more
    r = H.evaluate(rows_from(vals, exact=(1, 2), extra=edge), SIZES, FRACS, RATIOS, REF)["H3"]
    assert not r["supported"] and r["n_cells"] == 6 and r["min"] == H.SHARE_MIN


@pytest.mark.parametrize("same, ok", [(1 - 0.81 * 0.3, True), (1 - 0.79 * 0.3, False)])   # 0.8 has no exact binary form
def test_label_control_threshold(same, ok):
    vals = {(1, c): 0.3 for c in SIZES + RATIOS}
    extra = {(1, REF): {"rho_bar_same_label": same}}
    r = H.evaluate(rows_from(vals, extra=extra), SIZES, FRACS, RATIOS, REF)["H4"]
    assert r["supported"] is ok and r["datasets"]["1"]["Q"] == pytest.approx((1 - same) / 0.3)


def test_explainer_control_and_the_robustness_set():
    vals = trend_values([1, 2, 3])
    vals[(2, REF)] = 0.25                                       # E = 0.125 / 0.25 = 0.5 exactly: inclusive
    for d, e in ((2, 0.5), (3, 0.51)):
        vals[(d, "explainer")] = None
    rows = [r for r in rows_from({k: v for k, v in vals.items() if v is not None}, exact=(1,))]
    inst_ref = {d: vals[(d, REF)] for d in (2, 3)}
    for d, e in ((2, 0.5), (3, 0.51)):
        rows += [{"dataset_id": d, "seed": s, "condition": "explainer", "shapley": "approximate", "query": q,
                  "rho_bar_explainer": 1 - e * inst_ref[d], "W_explainer": 0.0} for s in (1, 2, 3) for q in range(3)]
    r = H.evaluate(rows, SIZES, FRACS, RATIOS, REF)
    assert r["H5"]["datasets"]["2"]["E"] == pytest.approx(0.5) and r["H5"]["separable"] == [2]
    assert r["robustness"]["H1_without_inseparable"]["datasets"] == [1, 2]
    assert r["robustness"]["H1_exact_only"]["datasets"] == [1]


def test_bootstrap_between_counts_cells():
    vals = trend_values([1])
    vals[(1, "bootstrap-1.00")] = (vals[(1, REF)] + vals[(1, "size-0.80")]) / 2       # W in between
    assert H.evaluate(rows_from(vals), SIZES, FRACS, RATIOS, REF)["H6"]["between"] == "3/3"
    vals[(1, "bootstrap-1.00")] = vals[(1, REF)] + 0.01                                # less stable than the reference
    assert H.evaluate(rows_from(vals), SIZES, FRACS, RATIOS, REF)["H6"]["between"] == "0/3"


@pytest.mark.parametrize("alpha, nearer_sqrt", [(0.5, True), (1.0, False)])
def test_first_order_law_recovers_the_exponent(alpha, nearer_sqrt):
    vals = {}
    for d in range(1, 10):
        floor, c = 0.02 * d, 0.05 + 0.01 * d
        for f, name in zip(FRACS, SIZES):
            vals[(d, name)] = 2 * (floor + c * X(f) ** alpha)          # kendall_distance = instability / 2
        for name in RATIOS:
            vals[(d, name)] = vals[(d, REF)]
    L1 = H.evaluate(rows_from(vals), SIZES, FRACS, RATIOS, REF)["L1"]
    assert L1["eligible"] == 9 and L1["alpha_median"] == pytest.approx(alpha, abs=1e-6)
    assert L1["R_sqrt_law"] == pytest.approx((np.sqrt(3) - 1) / (1 - 0.5))
    assert L1["nearer_sqrt_law"] == (9 if nearer_sqrt else 0) and L1["supported"] is nearer_sqrt
    assert L1["p"] == pytest.approx(1 / 512 if nearer_sqrt else 1.0)


def test_first_order_law_needs_a_falling_distance():
    vals = trend_values([1, 2])
    vals[(2, "size-0.50")] = vals[(2, "size-0.25")] + 0.1                     # not decreasing with size
    L1 = H.evaluate(rows_from(vals), SIZES, FRACS, RATIOS, REF)["L1"]
    assert L1["eligible"] == 1 and L1["datasets"]["2"]["eligible"] is False


def test_label_control_bound_is_inclusive():
    vals = {(1, c): 0.5 for c in SIZES + RATIOS}               # 1 - rho_bar = 0.5, 1 - 0.6 = 0.4: Q = 0.8 exactly
    r = H.evaluate(rows_from(vals, extra={(1, REF): {"rho_bar_same_label": 0.6}}), SIZES, FRACS, RATIOS, REF)["H4"]
    assert r["datasets"]["1"]["Q"] == H.Q_MIN and r["supported"]
