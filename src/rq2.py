"""
RQ2: local rule surrogates of TabPFN (W-Araucana V1 and V2, LIME), chunk by chunk.

A chunk is one (dataset, seed, context). The contexts are those of RQ1: the first context drawn
at each size level, and the second context drawn at the reference size (the same random streams
as the RQ1 runner, so the same rows). The queries are RQ1's. For every query the held-out
evaluation set E is the RQ2_N_EVAL test rows nearest to it (the query excluded) under the
unweighted mixed distance; it depends on the query only, so every method and every context is
scored on the same rows.

Records, one JSON object per line:
  context      the context (size, class counts, row-index checksum, the model's column types)
  evaluation   query q, its test index, the test indices of E, f(z; C) on E and f(x; C)
  explanation  method, query, whether it explained, the surrogate's labels on E and at x, and
               its own statistics (rule length, depth, neighbourhood size, expansion, weights,
               or LIME's features, coefficients and R^2)
Fidelity, its transfer between contexts and the bounds are computed by the analysis from these
records; nothing here is a summary.
"""
from __future__ import annotations
import hashlib
import zlib

import numpy as np

from src import rq1 as R
from src.neighbourhood import mixed, nearest
from src.waraucana import WAraucana

METHODS = ("V1", "V2", "LIME")


def context_names(size_levels, reference: float, second_reference: bool = True) -> list[tuple[str, float, int]]:
    """(name, size, which draw of that size's stream) for every context of a (dataset, seed)."""
    out = [(R.reference_name(f), f, 0) for f in sorted(size_levels)]
    if second_reference:
        out.append((R.reference_name(reference) + "b", reference, 1))
    return out


def draw_context(X_pool, y_pool, seed: int, did: int, frac: float, which: int):
    """The context drawn `which`-th at size frac, exactly as RQ1 draws it (X, y, row indices)."""
    cond = R.Condition(R.reference_name(frac), "size", frac)
    return R.draw_contexts(X_pool, y_pool, cond, which + 1, R.condition_rng(seed, did, cond.name))[which]


def broad_k(n_context: int, frac: float, k_min: int, k_max: int) -> int:
    """Rows of the broad neighbourhood of the W-Araucana weights: frac of |C|, clipped to
    [k_min, k_max] and to |C|."""
    return int(min(max(k_min, round(frac * n_context)), k_max, n_context))


def query_index(n_test: int, n_queries: int, seed: int) -> np.ndarray:
    """RQ1's queries (scripts.run_rq1 / src.rq1.run_plan)."""
    return np.random.default_rng(seed).choice(n_test, size=min(n_queries, n_test), replace=False)


def evaluation_index(X_test, q: int, categorical, n_eval: int) -> np.ndarray:
    d = mixed(X_test, X_test[q], categorical)
    d[q] = np.inf                                       # never the query itself
    return nearest(d, min(n_eval, len(d) - 1))


def method_seed(seed: int, context: str, method: str, q: int) -> int:
    return zlib.crc32(f"{seed}/{context}/{method}/{q}".encode()) & 0x7FFFFFFF


class LimeSurrogate:
    """lime's tabular explainer with its defaults (quartile discretisation, kernel width
    0.75 sqrt(d)), fitted for the positive class. With discretisation every column becomes the
    indicator "same bin (or level) as x" and lime's ridge model is linear in these indicators, so
    the surrogate's prediction at any row z is intercept + sum of coefficients over the selected
    columns where z is in x's bin, labelled at 1/2."""

    def __init__(self, X_context, categorical, n_features: int, n_samples: int, random_state: int):
        from lime.lime_tabular import LimeTabularExplainer
        self.explainer = LimeTabularExplainer(np.asarray(X_context, dtype=float), mode="classification",
                                              categorical_features=list(categorical or []),
                                              discretize_continuous=True, random_state=random_state)
        self.n_features, self.n_samples = n_features, n_samples

    def _bins(self, Z) -> np.ndarray:
        return self.explainer.discretizer.discretize(np.atleast_2d(np.asarray(Z, dtype=float)))

    def explain(self, x, predict_proba) -> dict:
        x = np.asarray(x, dtype=float).ravel()
        exp = self.explainer.explain_instance(x, predict_proba, labels=(1,), num_features=self.n_features,
                                              num_samples=self.n_samples)
        feats = [int(j) for j, _ in exp.local_exp[1]]
        return {"x": x, "x_bins": self._bins(x)[0], "features": feats,
                "coefficients": [float(c) for _, c in exp.local_exp[1]], "intercept": float(exp.intercept[1]),
                "score": float(exp.score), "local_pred": float(np.ravel(exp.local_pred)[0])}

    def predict_value(self, result: dict, Z) -> np.ndarray:
        same = (self._bins(Z)[:, result["features"]] == result["x_bins"][result["features"]]).astype(float)
        return result["intercept"] + same @ np.asarray(result["coefficients"])

    def predict(self, result: dict, Z) -> np.ndarray:
        return (self.predict_value(result, Z) >= 0.5).astype(int)


def _labels(p) -> list[int]:
    return (np.asarray(p) >= 0.5).astype(int).tolist()


def run_chunk(X_c, y_c, idx, pool_size: int, X_test, queries_q, categorical, est, seed: int,
              context: str, settings: dict) -> list[dict]:
    """Every method on every query under one fitted context. settings: n_eval, neighborhood_frac,
    max_depth, top_k, broad_k, perm_repeats, lime_samples, lime_features."""
    X_test = np.asarray(X_test, dtype=float)
    records = [R._context_record(0, X_c, y_c, idx, categorical, pool_size, est=est)]
    proba = lambda Z: np.asarray(est.predict_proba(np.atleast_2d(Z)), dtype=float)
    for q, t in enumerate(queries_q):
        x = X_test[t]
        e = evaluation_index(X_test, int(t), categorical, settings["n_eval"])
        p_all = proba(np.vstack([X_test[e], x]))[:, 1]
        records.append({"record": "evaluation", "query": q, "test_index": int(t), "e_index": [int(i) for i in e],
                        "p_e": p_all[:-1].tolist(), "p_x": float(p_all[-1])})
        for method in ("V1", "V2"):
            wa = WAraucana(X_c, y_c, est, categorical, use_weighting=(method == "V2"),
                           neighborhood_frac=settings["neighborhood_frac"], max_depth=settings["max_depth"],
                           top_k=settings["top_k"], random_state=method_seed(seed, context, method, q),
                           broad_k=settings["broad_k"], perm_repeats=settings["perm_repeats"])
            r = wa.explain(x)
            rec = {"record": "explanation", "method": method, "query": q, "explained": r["explained"],
                   "n_neighbours": r["n_neighbours"], "m": r["m"], "expanded": r["expanded"],
                   "exhausted": r["exhausted"], "weights_fallback": r["weights_fallback"]}
            if method == "V2":
                rec["weights"] = np.asarray(r["weights"], dtype=float).tolist()
            if r["explained"]:
                rec.update(s_e=wa.surrogate_predict(r, X_test[e]).astype(int).tolist(),
                           s_x=int(wa.surrogate_predict(r, x[None])[0]), fidelity_fit=r["fidelity_fit"],
                           neighbourhood_size=r["neighbourhood_size"], rule_length=r["rule_length"],
                           tree_depth=r["tree_depth"], n_internal_nodes=r["n_internal_nodes"],
                           top_features=r["top_features"], rule=r["rule"])
            else:
                rec["reason"] = r["reason"]
            records.append(rec)
        lime = LimeSurrogate(X_c, categorical, settings["lime_features"], settings["lime_samples"],
                             method_seed(seed, context, "LIME", q))
        r = lime.explain(x, proba)
        records.append({"record": "explanation", "method": "LIME", "query": q, "explained": True,
                        "s_e": lime.predict(r, X_test[e]).tolist(), "s_x": int(lime.predict(r, x[None])[0]),
                        "features": r["features"], "coefficients": r["coefficients"], "intercept": r["intercept"],
                        "score": r["score"], "local_pred": r["local_pred"],
                        "local_pred_recomputed": float(lime.predict_value(r, x[None])[0])})
    return records


def chunk_digest(records: list[dict]) -> str:
    """Checksum of the evaluation sets of a chunk, so the analysis can tell that two contexts of
    one (dataset, seed) scored the same rows."""
    e = [r["e_index"] for r in records if r["record"] == "evaluation"]
    return hashlib.sha256(repr(e).encode()).hexdigest()
