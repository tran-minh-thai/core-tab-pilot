import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pytest

from src import rq1 as R
from src.exact_shapley import baseline_values
from src.l1_models import MeanLossLogistic, NadarayaWatson, PoolModel, PoolPreprocessor, median_bandwidth
from scripts import l1_positive as LP


def _pool(n=120, seed=0):
    """Two numeric columns, one categorical column with 3 levels, labels from a noisy rule."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n), rng.integers(0, 3, n).astype(float)])
    y = ((X[:, 0] + 0.5 * X[:, 1] + (X[:, 2] == 2) + rng.normal(scale=0.7, size=n)) > 0.3).astype(int)
    return X, y, [2]


def _gap(pm, X, y, Q):
    """Largest change of the predicted probabilities when every context row is doubled, or reordered."""
    a = pm.fit_estimator(X, y).predict_proba(Q)
    b = pm.fit_estimator(np.concatenate([X, X]), np.concatenate([y, y])).predict_proba(Q)
    perm = np.random.default_rng(1).permutation(len(y))
    c = pm.fit_estimator(X[perm], y[perm]).predict_proba(Q)
    return max(np.abs(a - b).max(), np.abs(a - c).max())


# ---------- faults injected on purpose; each must be caught ----------

class NWBandwidthFromK(PoolModel):
    """Fault 1: a Silverman-like bandwidth that shrinks with the context size."""
    def fit_estimator(self, X_C, y_C):
        return NadarayaWatson(self.prep, self.h * (len(y_C) / self.n_pool) ** -0.2).fit(X_C, y_C)


class LogisticSummedLoss(PoolModel):
    """Fault 2: a C fixed on the summed loss, i.e. lam scaled by 1/k instead of fixed."""
    def fit_estimator(self, X_C, y_C):
        est = MeanLossLogistic(self.prep, self.n_pool)
        est.lam = 0.5 / len(y_C)
        return est.fit(X_C, y_C)


class ContextStandardised(PoolModel):
    """Fault 3: the numeric columns standardised with the statistics of the context."""
    def __init__(self, kind, X_pool, categorical, ddof=0):
        super().__init__(kind, X_pool, categorical)
        self.ddof = ddof

    def fit_estimator(self, X_C, y_C):
        X_C = np.asarray(X_C, dtype=float)
        mu, sd = X_C.mean(axis=0), X_C.std(axis=0, ddof=self.ddof)
        num = self.prep.numeric
        inner = super().fit_estimator(X_C, y_C)

        class Wrapped:
            classes_ = inner.classes_
            stats = (mu[num], sd[num])

            def predict_proba(self, Q):
                Q = np.array(Q, dtype=float, ndmin=2)
                Q[:, num] = (Q[:, num] - mu[num]) / sd[num]
                return inner.predict_proba(Q)
        Xs = X_C.copy(); Xs[:, num] = (Xs[:, num] - mu[num]) / sd[num]
        inner.fit(Xs, y_C)
        return Wrapped()


@pytest.mark.parametrize("kind", ["nw", "logreg"])
def test_doubling_and_reordering_leave_the_models_unchanged(kind):
    X, y, cat = _pool()
    pm = PoolModel(kind, X, cat)
    assert _gap(pm, X[:60], y[:60], X[60:]) < 1e-12


def test_injected_faults_are_caught():
    X, y, cat = _pool()
    ctx, Q = (X[:60], y[:60]), X[60:]
    assert _gap(NWBandwidthFromK("nw", X, cat), *ctx, Q) > 1e-3                 # fault 1
    assert _gap(LogisticSummedLoss("logreg", X, cat), *ctx, Q) > 1e-3           # fault 2
    # Fault 3 with ddof = 0 is a functional of P_C, so doubling cannot see it (it does keep (A0));
    # it is caught by the pool-fixed preprocessing check below. With ddof = 1 doubling sees it too.
    for kind in ("nw", "logreg"):
        assert _gap(ContextStandardised(kind, X, cat, ddof=0), *ctx, Q) < 1e-10
        assert _gap(ContextStandardised(kind, X, cat, ddof=1), *ctx, Q) > 1e-6
        a = ContextStandardised(kind, X, cat).fit_estimator(X[:60], y[:60])
        b = ContextStandardised(kind, X, cat).fit_estimator(X[60:], y[60:])
        assert not np.allclose(a.stats[0], b.stats[0])                            # caught here


def test_preprocessing_and_penalty_are_fixed_on_the_pool():
    X, y, cat = _pool()
    pm = PoolModel("logreg", X, cat)
    e1, e2 = pm.fit_estimator(X[:30], y[:30]), pm.fit_estimator(X[:90], y[:90])
    assert e1.prep is e2.prep is pm.prep
    assert e1.lam == e2.lam == 1 / (2 * len(X))                                  # lam does not change with k
    nw = PoolModel("nw", X, cat)
    assert nw.fit_estimator(X[:30], y[:30]).h == nw.fit_estimator(X[:90], y[:90]).h == median_bandwidth(nw.prep.transform(X))
    Z = PoolPreprocessor(X, cat).transform([[0.1, 0.2, 2.0], [0.1, 0.2, 7.0]])
    assert Z.tolist() == [[0.1, 0.2, 0.0, 0.0, 1.0], [0.1, 0.2, 0.0, 0.0, 0.0]]  # unseen level -> zeros


def test_mean_loss_logistic_matches_scikit_learn_with_C_n_over_k():
    from sklearn.linear_model import LogisticRegression
    X, y, cat = _pool()
    pm = PoolModel("logreg", X, cat)
    for k in (40, 120):
        est = pm.fit_estimator(X[:k], y[:k])
        assert est.converged_
        sk = LogisticRegression(C=len(X) / k, tol=1e-12, max_iter=10000).fit(pm.prep.transform(X[:k]), y[:k])
        assert np.abs(est.coef_ - sk.coef_.ravel()).max() < 1e-6
        assert abs(est.intercept_ - sk.intercept_[0]) < 1e-6


def test_nadaraya_watson_by_hand():
    X, y, cat = _pool()
    pm = PoolModel("nw", X, cat)
    est = pm.fit_estimator(X[:50], y[:50])
    Z, q = pm.prep.transform(X[:50]), pm.prep.transform(X[70:71])[0]
    w = np.exp(-((Z - q) ** 2).sum(axis=1) / (2 * pm.h ** 2))
    assert abs(est.predict_proba(X[70:71])[0, 1] - (w @ y[:50]) / w.sum()) < 1e-12


def test_blocked_exact_shapley_equals_the_one_call_version():
    X, y, cat = _pool()
    for kind in ("nw", "logreg"):
        est = PoolModel(kind, X, cat).fit_estimator(X[:60], y[:60])
        base = baseline_values(X[:60], cat)
        phi, prob = LP.exact_phi(est, base, X[60:70], block=3)                    # blocks that split the 8 coalitions
        ref, ref_prob = R._exact_phi(est, base, X[60:70])
        assert np.abs(phi - ref).max() < 1e-14 and np.abs(prob - ref_prob).max() < 1e-14


@pytest.mark.parametrize("kind,fault", [("nw", None), ("logreg", None), ("nw", NWBandwidthFromK), ("logreg", LogisticSummedLoss)])
def test_registered_a0_rule_on_the_two_models_and_the_faults(kind, fault):
    X, y, cat = _pool(n=400)                   # at n = 200 the logistic model's half_doubled ratio is 0.049 (UNTESTED)
    pm = (fault or PoolModel)(kind, X[:350], cat)
    r = LP.a0_check(pm, X[:350], y[:350], X[350:380], cat, seed=11, did=0)
    if fault is None:
        assert r["status"] == "invariant" and r["status_revised"] == "met"
    else:
        assert r["status"] != "invariant" and r["status_revised"] == "not met"


def _kendall_distance(phi):
    """Independent: mean over context pairs of the share of feature pairs in opposite strict order."""
    a = np.abs(phi)
    M, d = a.shape
    tot = []
    for m in range(M):
        for n in range(m + 1, M):
            s = [np.sign(a[m, i] - a[m, j]) * np.sign(a[n, i] - a[n, j]) < 0 for i in range(d) for j in range(i + 1, d)]
            tot.append(np.mean(s))
    return float(np.mean(tot))


def test_R_and_alpha_recomputed_from_the_raw_files():
    path = f"{LP.ROOT}/analysis.json"
    if not os.path.exists(path):
        pytest.skip(f"{path} does not exist yet")
    from src.rq1_analysis import read_chunk, _context_explanations
    from src.rq1_hypotheses import _r_law
    res = json.load(open(path))
    checked = 0
    for kind, m in res["models"].items():
        for did, entry in m["per_dataset"].items():
            D = {}
            for c in LP.SIZE_NAMES + [LP.BOOTSTRAP]:
                vals = []
                for s in (11, 22, 33):
                    meta, recs = read_chunk(f"{LP.ROOT}/{kind}", int(did), s, c)
                    phi, _ = _context_explanations(meta, recs, c)
                    vals += [_kendall_distance(phi[:, q, :]) for q in range(phi.shape[1])]
                D[c] = np.mean(vals)
            got = m["L1_all_datasets"]["datasets"][did]
            assert np.allclose(got["D"], [D[c] for c in LP.SIZE_NAMES], rtol=0, atol=1e-12)
            d = [D[c] for c in LP.SIZE_NAMES]
            if got["eligible"]:
                Rv = (d[0] - d[1]) / (d[1] - d[2])
                assert abs(got["R"] - Rv) < 1e-9
                if np.isfinite(got["alpha"]):
                    assert abs(_r_law(got["alpha"], [3.0, 1.0, 0.25]) - Rv) < 1e-8
            boot = m["L1_all_datasets"]["bootstrap_over_reference"][did]
            assert abs(boot - D[LP.BOOTSTRAP] / D[LP.REFERENCE]) < 1e-12
            checked += 1
    assert checked == 14, checked
