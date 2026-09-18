"""
Statistical analysis helpers: mean +/- std across seeds, median with a bootstrap
confidence interval, and a Wilcoxon signed-rank test for paired comparisons.
"""
from __future__ import annotations
import numpy as np
from scipy.stats import wilcoxon


def mean_std(values) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    return {"mean": float(np.mean(v)) if v.size else float("nan"),
            "std": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
            "n": int(v.size)}


def bootstrap_ci(values, n_boot: int = 1000, ci: float = 0.95, stat=np.median,
                 seed: int = 0) -> dict:
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return {"point": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    boot = np.array([stat(rng.choice(v, size=v.size, replace=True)) for _ in range(n_boot)])
    a = (1 - ci) / 2
    return {"point": float(stat(v)),
            "lo": float(np.quantile(boot, a)),
            "hi": float(np.quantile(boot, 1 - a))}


def paired_wilcoxon(a, b) -> dict:
    """Paired comparison, e.g. explanation instability against prediction instability."""
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if a.size < 1 or np.all(a == b):
        return {"stat": float("nan"), "p": float("nan"), "n": int(a.size)}
    try:
        s, p = wilcoxon(a, b)
        return {"stat": float(s), "p": float(p), "n": int(a.size)}
    except ValueError:
        return {"stat": float("nan"), "p": float("nan"), "n": int(a.size)}
