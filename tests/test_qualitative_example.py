import numpy as np

from scripts import qualitative_example as QE


def _phi():
    """M = 10 contexts (0-4 calibration, 5-9 test), 4 queries, d = 3; see the comments per query."""
    phi = np.zeros((10, 4, 3))
    phi[:, 0] = [2.0, 0.5, 0.3]                        # q0: every pair certified, none uncertified
    lo, hi = (0.1, 0.4), (0.35, 0.3)                   # |phi1| - |phi2| = -0.3 or +0.05
    cal = [lo, hi, hi, lo, hi]                         # Delta_hat(1,2) = -0.09, K = 3, b_iid = 1
    for q, test in ((1, [hi, lo, hi, hi, hi]),         # f = 0.8, keeps on context 6, reversed on 5
                    (2, [hi] * 5),                     # f = 1.0: no test context keeps the order
                    (3, [hi, lo, lo, lo, hi])):        # f = 0.4
        for m, (a, b) in enumerate(cal + test):
            phi[m, q] = [2.0, a, b]
        phi[0, q, 0] = 0.15                            # pair (0,2): K = 1; pair (0,1): still K = 0
    return phi


def test_selection_by_hand():
    sel = QE.select(_phi(), QE.MC.CAL, QE.MC.TEST)
    ii, jj = sel["pairs"]
    assert (sel["query"], sel["fallback"], sel["eligible_queries"]) == (1, False, 2)
    assert (ii[sel["uncertified"]], jj[sel["uncertified"]]) == (1, 2)
    assert (ii[sel["certified"]], jj[sel["certified"]]) == (0, 1)      # (0,2) weighs more but has K = 1


def test_report_by_hand():
    phi = _phi()
    sel = QE.select(phi, QE.MC.CAL, QE.MC.TEST)
    names = ["a", "b", "c"]
    u = QE.pair_report(phi, sel, sel["uncertified"], 1, QE.MC.CAL, QE.MC.TEST, names)
    assert u["Gamma_sign_calibration"] == [-1, 1, 1, -1, 1] and u["Delta_hat_sign"] == -1
    assert (u["K"], u["B_iid"], u["reversal_frequency_f"]) == (3, 1.0, 0.8)
    c = QE.pair_report(phi, sel, sel["certified"], 1, QE.MC.CAL, QE.MC.TEST, names)
    assert c["K"] == 0 and c["B_iid"] == QE.MC.beta_nk(5, 0) and c["Gamma_sign_test"] == [1] * 5
    assert QE.ranks_by_abs(np.array([0.1, -0.5, 0.3])) == [3, 1, 2]


def test_fallback_when_no_query_has_both_kinds():
    phi = _phi()[:, :1]
    sel = QE.select(phi, QE.MC.CAL, QE.MC.TEST)
    assert sel["fallback"] and sel["eligible_queries"] == 0
