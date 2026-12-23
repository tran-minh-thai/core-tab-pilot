"""The tools of the exact rerun: comparability checks, tie correction, baseline switches, curvature."""
from __future__ import annotations

import copy
import os

import numpy as np
import pytest

from src import metrics as MT
from src.rq1_analysis import _context_explanations, read_chunk

BASE, EXACT = "results/rq1_M10_nq30", "results/rq1_M10_nq30_exact"
CASE = (29, 11, "size-0.50")
TOL = 1e-5
needs_data = pytest.mark.skipif(not os.path.isdir(os.path.join(EXACT, "29")), reason="the exact root is not in this checkout")


@pytest.fixture(scope="module")
def case():
    """The two chunks of one case, and query values rebuilt so that a feature equals the baseline exactly
    where the stored phi says so in every context (the table itself needs a download)."""
    ma, ra = read_chunk(BASE, *CASE)
    me, re_ = read_chunk(EXACT, *CASE)
    phi, _ = _context_explanations(me, re_, "")
    B = np.array([r["baseline"] for r in sorted((r for r in re_ if r["record"] == "context"), key=lambda r: r["m"])])
    Q = np.full(phi.shape[1:], np.inf)
    for q in range(Q.shape[0]):
        for j in range(Q.shape[1]):
            z = phi[:, q, j] == 0
            if z.any():
                Q[q, j] = B[np.argmax(z), j]
    return ma, ra, me, re_, Q


def _verdict(ma, ra, me, re_, Q):
    from scripts.oddshap_error import check_chunk, verdict
    ch = check_chunk(ma, ra, me, re_, Q, TOL)
    return verdict(ch, TOL), ch


@needs_data
def test_real_chunk_passes_and_counts_its_cells(case):
    ok, ch = _verdict(*case)
    assert ok and ch["contexts"] == 10 and ch["probabilities"] == 300 and ch["null_cells"] > 0 and ch["cross_terms"] == 270


@needs_data
def test_injected_null_player_treated_as_active_is_caught(case):
    ma, ra, me, re_, Q = case
    bad = copy.deepcopy(re_)
    r = next(r for r in bad if r["record"] == "explanation" and 0.0 in r["phi"])
    r["k"] += 1                                                 # enumerated as if the feature were active
    ok, ch = _verdict(ma, ra, me, bad, Q)
    assert not ok and ch["k_wrong"] == 1 and ch["null_cells_not_zero"] == 0
    bad = copy.deepcopy(re_)
    r = next(r for r in bad if r["record"] == "explanation" and 0.0 in r["phi"])
    r["phi"][r["phi"].index(0.0)] = 1e-9                         # a nonzero value for a null player
    ok, ch = _verdict(ma, ra, me, bad, Q)
    assert not ok and ch["null_cells_not_zero"] == 1 and ch["k_wrong"] == 0


@needs_data
def test_injected_context_of_another_design_is_caught(case):
    ma, ra, me, re_, Q = case
    other_meta, other = read_chunk(EXACT, CASE[0], CASE[1], "size-0.80")
    ok, ch = _verdict(ma, ra, other_meta, other, Q)
    assert not ok and ch["contexts_equal"] == 0 and ch["prob_over_tolerance"] > 0


@needs_data
def test_injected_wrong_cross_term_is_caught(case):
    ma, ra, me, re_, Q = case
    bad = copy.deepcopy(re_)
    r = next(r for r in bad if r["record"] == "cross")
    j = int(np.argmax(np.abs(r["phi_m_base0"]))); r["phi_m_base0"][j] += 1e-3
    ok, ch = _verdict(ma, ra, me, bad, Q)
    assert not ok and ch["cross_efficiency_max_spread"] > 5e-4
    assert ch["decomposition_max_gap"] < 1e-12          # the sum identity cannot see it: it is algebraic


@needs_data
def test_dropping_the_tie_correction_changes_w_on_exact_values(case):
    """Kendall's W with ties: 12 S / (M^2 (d^3 - d) - M T). Written here from the definition."""
    from scipy.stats import rankdata
    phi, _ = _context_explanations(case[2], case[3], "")
    moved = 0
    for q in range(phi.shape[1]):
        R = np.array([rankdata(np.abs(row)) for row in phi[:, q]]); M, d = R.shape
        S = ((R.sum(0) - M * (d + 1) / 2) ** 2).sum()
        T = sum((c ** 3 - c).sum() for c in (np.unique(row, return_counts=True)[1] for row in R))
        corrected, plain = 12 * S / (M ** 2 * (d ** 3 - d) - M * T), 12 * S / (M ** 2 * (d ** 3 - d))
        assert MT.kendalls_w(phi[:, q]) == pytest.approx(corrected, abs=1e-12)
        moved += abs(corrected - plain) > 1e-4
    assert moved > 0


def test_switch_shares_split_by_mode():
    from scripts.baseline_switch import switch_shares
    M, Q, d = 4, 2, 3
    phi = np.zeros((M, Q, d)); m0 = phi.copy(); zm = phi.copy()
    phi[1:3, :, 0] = m0[1:3, :, 0] = 1.0                         # contexts 1, 2: only the model changed
    phi[3, :, 1] = zm[3, :, 1] = 2.0                             # context 3: only the baseline changed
    B = np.array([[0.1, 1.0, 5.0]] * 3 + [[0.3, 2.0, 5.0]])
    r = switch_shares(phi, m0, zm, B, [1, 2])
    assert (r["contexts_same_mode"], r["contexts_switched"]) == (2, 1)
    assert r["share_same_mode"] == 1.0 and r["share_switched"] == 0.0 and r["switched_features"] == {"1": 1}
    assert r["share_registered"] == pytest.approx(2 / 6)
    r = switch_shares(phi, m0, zm, B, [])                        # no categorical feature: nothing can switch
    assert r["contexts_switched"] == 0 and r["share_switched"] is None


def test_curvature_marks_unordered_seeds():
    from scripts.figure2_data import curvature, panel_b
    assert curvature([3.0, 2.0, 1.5]) == (2.0, True)
    assert curvature([3.0, 2.0, 2.0]) == (None, False)
    p = panel_b({11: [3.0, 2.0, 1.0], 22: [2.0, 2.5, 1.0]})
    assert not p["seeds"]["22"]["ordered"] and p["seeds"]["11"]["R"] == 1.0
    assert p["R"] == pytest.approx((2.5 - 2.25) / 1.25)           # of the mean D, not the mean of the ratios


def test_pair_errors_counts_ties_apart():
    from scripts.oddshap_error import pair_errors
    exact = np.array([[[3.0, -1.0, 0.0, 0.0]]]); approx = np.array([[[1.0, 2.0, 1e-5, -2e-5]]])
    r = pair_errors(approx, exact, np.array([[True, False, False, False, False, False]]))
    assert (r["pairs"], r["pairs_differ"], r["reversed"], r["exact_ties"], r["exact_ties_ordered"]) == (6, 5, 1, 1, 1)
    assert (r["certified_differ"], r["certified_reversed"]) == (1, 1)
