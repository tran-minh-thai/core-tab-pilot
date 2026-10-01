"""
Metric definitions. Every function here is PURE and testable independently of TabPFN or
OpenML, which is why this module is the part that has to be exactly right.

Convention: an attribution phi(x;C) is a d-dimensional vector and "importance" is |phi|.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import rankdata


def _importance_ranks(attrs: np.ndarray) -> np.ndarray:
    """attrs: (M, d) -> ranks (M, d), where rank 1 is the most important (largest |phi|)."""
    return np.vstack([rankdata(-np.abs(row), method="average") for row in attrs])


def kendalls_w(attrs: np.ndarray) -> float:
    """
    Kendall's W (coefficient of concordance) over M feature rankings. W in [0,1], where 1
    means perfect agreement. Instability is 1 - W, see instability(). Ties are corrected
    using the standard formula.
    """
    attrs = np.asarray(attrs, dtype=float)
    M, d = attrs.shape
    if M < 2 or d < 2:
        return float("nan")
    ranks = _importance_ranks(attrs)              # (M, d)
    rank_sums = ranks.sum(axis=0)                  # (d,)
    S = np.sum((rank_sums - rank_sums.mean()) ** 2)
    # tie correction
    tie_corr = 0.0
    for i in range(M):
        _, counts = np.unique(ranks[i], return_counts=True)
        tie_corr += np.sum(counts ** 3 - counts)
    denom = (M ** 2) * (d ** 3 - d) - M * tie_corr
    if denom <= 0:
        return float("nan")
    return float(12.0 * S / denom)


def instability(attrs: np.ndarray) -> float:
    """1 - Kendall's W. This is the primary explanation-stability measure."""
    w = kendalls_w(attrs)
    return float("nan") if np.isnan(w) else 1.0 - w


def mean_pairwise_spearman(attrs: np.ndarray) -> float:
    """Mean Spearman correlation between the importance (|phi|) rankings of all pairs of rows.
    With no ties, 1 - W = (M - 1) / M * (1 - this); unlike W it does not depend on M."""
    from scipy import stats
    a = np.abs(np.asarray(attrs, dtype=float))
    M = a.shape[0]
    if M < 2:
        return float("nan")
    rho = np.atleast_2d(stats.spearmanr(a, axis=1).statistic)
    if rho.shape != (M, M):                          # M == 2 returns a scalar
        rho = np.array([[1.0, float(rho[0, 0])], [float(rho[0, 0]), 1.0]])
    return float(np.nanmean(rho[np.triu_indices(M, 1)]))


def top_k_jaccard(attrs: np.ndarray, k: int = 5) -> float:
    """Mean pairwise Jaccard similarity between the top-k most important feature sets."""
    attrs = np.asarray(attrs, dtype=float)
    M, d = attrs.shape
    k = min(k, d)
    tops = [set(np.argsort(-np.abs(attrs[i]))[:k]) for i in range(M)]
    sims = []
    for i in range(M):
        for j in range(i + 1, M):
            u = len(tops[i] | tops[j])
            sims.append((len(tops[i] & tops[j]) / u) if u else 1.0)
    return float(np.mean(sims)) if sims else float("nan")


def discordance_by_pair(attrs: np.ndarray) -> np.ndarray:
    """
    Rank disagreement between M attributions, split by feature pair. Entry (i, j), i < j, counts
    the pairs of contexts that order |phi_i| and |phi_j| in opposite strict directions; a tie in
    either context is not a disagreement. The total over all entries is the Kendall distance
    summed over context pairs, so the share of one feature pair is exact. Returns (d, d), upper
    triangle filled, zeros elsewhere.

    For a feature pair, the disagreeing context pairs are those with one context in each
    strict direction, so the count is (#contexts with |phi_i| > |phi_j|) x (#with <).
    """
    a = np.abs(np.asarray(attrs, dtype=float))
    M, d = a.shape
    sign = np.sign(a[:, :, None] - a[:, None, :])             # (M, d, d)
    out = (sign > 0).sum(axis=0) * (sign < 0).sum(axis=0)
    return np.triu(out, k=1).astype(int)


def kendall_distance(attrs: np.ndarray) -> float:
    """
    Mean normalised Kendall distance between the M rankings of |phi|: over every pair of
    contexts, the fraction of feature pairs ordered in opposite strict directions. 0 when all
    rankings agree, 1/2 on average for independent random rankings; without ties it equals
    (1 - mean Kendall tau) / 2. NaN for fewer than two contexts or features.
    """
    a = np.asarray(attrs, dtype=float)
    M, d = a.shape
    if M < 2 or d < 2:
        return float("nan")
    return float(discordance_by_pair(a).sum() / (M * (M - 1) / 2 * d * (d - 1) / 2))


def cosine_dispersion(attrs: np.ndarray) -> float:
    """1 - mean cosine(phi_i, phi_bar). 0 means every vector points the same way."""
    attrs = np.asarray(attrs, dtype=float)
    mean = attrs.mean(axis=0)
    nm = np.linalg.norm(mean)
    if nm == 0:
        return float("nan")
    cs = []
    for i in range(attrs.shape[0]):
        ni = np.linalg.norm(attrs[i])
        if ni == 0:
            continue
        cs.append(float(np.dot(attrs[i], mean) / (ni * nm)))
    return float(1.0 - np.mean(cs)) if cs else float("nan")


def prediction_instability(probs: np.ndarray) -> dict:
    """
    Control for the explanation-stability measure: how unstable the PREDICTION is across
    the same M resamples. probs: (M,) positive-class probabilities.
      flip_rate  - fraction of draws whose label differs from the majority (coarse: class only)
      prob_std   - standard deviation of the probability (fine: how much it moves even when
                   the predicted class does not change)
      confidence - |mean(p) - 0.5| * 2 in [0,1]: 0 is right on the decision boundary, 1 is
                   very confident
    'confidence' is a DIAGNOSTIC: if every query is high-confidence then a prediction
    instability of 0 is trivial and the decoupling argument is weak, which is the case for
    switching to QUERY_MODE='boundary'.
    """
    probs = np.asarray(probs, dtype=float).ravel()
    yhat = (probs >= 0.5).astype(int)
    majority = int(np.round(yhat.mean()))
    return {"flip_rate": float(np.mean(yhat != majority)),
            "prob_var": float(np.var(probs)),
            "prob_std": float(np.std(probs)),
            "confidence": float(abs(np.mean(probs) - 0.5) * 2.0)}


def local_fidelity(surrogate_pred: np.ndarray, blackbox_pred: np.ndarray) -> float:
    """Fraction of neighbourhood points where the surrogate agrees with the black box."""
    s = np.asarray(surrogate_pred).ravel()
    b = np.asarray(blackbox_pred).ravel()
    return float(np.mean(s == b))


def rule_complexity(tree) -> dict:
    """Explanation complexity of a fitted sklearn DecisionTreeClassifier."""
    n_nodes = tree.tree_.node_count
    n_leaves = int(tree.get_n_leaves())
    return {
        "depth": int(tree.get_depth()),
        "n_leaves": n_leaves,
        "n_internal": int(n_nodes - n_leaves),
    }
