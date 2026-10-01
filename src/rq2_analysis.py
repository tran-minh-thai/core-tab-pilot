"""
Per-query measures of the RQ2 chunks and the fidelity transfer between contexts, recomputed from
the raw records (black-box probabilities on E, surrogate labels on E and at x). Integrity first;
a failure raises ChunkError.

Integrity, per chunk:
  - the file's checksum and record counts are those of its .done.json (rq1_analysis.read_chunk);
  - one context record, whose model column types equal the declared ones (TabPFN runs);
  - one evaluation record per query, each with n_eval rows; one explanation per (method, query),
    and every explained one has a label for every row of E;
  - for LIME, the wrapper's prediction at x equals lime's own local prediction.
Integrity, per (dataset, seed): every context scored the same evaluation rows for every query.

Per (method, context, query):
  fid_e            agreement of the surrogate with f(.; C) on E           (the primary measure)
  fid_x            agreement at the query itself                          (AraucanaXAI's definition)
  fid_fit          agreement on the rows the tree was fitted on           (the W-Araucana manuscript's)
  balanced_fid_e   mean over the two labels of the agreement on E, when E holds both labels
  rule_length, tree_depth, n_internal_nodes, neighbourhood_size, expanded, exhausted (trees)
Transfer, per (method, query, C = the first reference context, C' = another context):
  delta  share of E whose label changes from C to C'; a  share of those rows on which the
  surrogate keeps the label under C; fid_e under C and C'; margin_bound  share of E whose margin
  |f(z; C) - 1/2| does not exceed |f(z; C') - f(z; C)|. The identity fid_C - fid_C' =
  delta (2a - 1) and the bound delta <= margin_bound hold for every record by construction; a
  deviation is a defect of the code and stops the analysis.
"""
from __future__ import annotations
import numpy as np

from src.rq1_analysis import ChunkError

IDENTITY_TOL = 1e-12


def _where(meta) -> str:
    return f"dataset {meta['dataset_id']} seed {meta['seed']} {meta['context']}"


def chunk_rows(meta: dict, records: list[dict]) -> tuple[list[dict], dict]:
    """Per-(method, query) rows of one chunk, and its evaluation records by query."""
    where = _where(meta)
    nq, n_eval, methods = meta["n_queries"], meta["settings"]["n_eval"], meta["methods"]
    ctx = [r for r in records if r["record"] == "context"]
    if len(ctx) != 1:
        raise ChunkError(f"{where}: {len(ctx)} context records, expected 1")
    typing = ctx[0].get("model_categorical")
    if typing is not None and list(typing) != list(meta.get("categorical") or []):
        raise ChunkError(f"{where}: the model's categorical columns {typing} differ from the declared "
                         f"{meta.get('categorical')}")
    ev = {r["query"]: r for r in records if r["record"] == "evaluation"}
    if sorted(ev) != list(range(nq)) or any(len(r["e_index"]) != n_eval or len(r["p_e"]) != n_eval for r in ev.values()):
        raise ChunkError(f"{where}: expected one evaluation record with {n_eval} rows for each of {nq} queries")
    ex = {}
    for r in (r for r in records if r["record"] == "explanation"):
        if (r["method"], r["query"]) in ex:
            raise ChunkError(f"{where}: two explanations of query {r['query']} by {r['method']}")
        ex[(r["method"], r["query"])] = r
    if set(ex) != {(m, q) for m in methods for q in range(nq)}:
        raise ChunkError(f"{where}: expected one explanation per method and query ({len(methods)} x {nq})")
    rows = []
    base = {"dataset_id": meta["dataset_id"], "seed": meta["seed"], "context": meta["context"], "frac": meta["frac"]}
    for (method, q), r in sorted(ex.items()):
        row = {**base, "method": method, "query": q, "explained": bool(r["explained"])}
        if method == "LIME" and abs(r["local_pred"] - r["local_pred_recomputed"]) > 1e-9:
            raise ChunkError(f"{where}: LIME query {q}: the wrapper's prediction at x differs from lime's own")
        if r["explained"]:
            s = np.asarray(r.get("s_e", []))
            if s.shape != (n_eval,):
                raise ChunkError(f"{where}: {method} query {q} has {s.size} labels on E, expected {n_eval}")
            lab = (np.asarray(ev[q]["p_e"]) >= 0.5).astype(int)
            row.update(fid_e=float(np.mean(s == lab)), fid_x=float(r["s_x"] == int(ev[q]["p_x"] >= 0.5)),
                       e_minority_share=float(min(lab.mean(), 1 - lab.mean())))
            both = len(np.unique(lab)) == 2
            row["balanced_fid_e"] = float(np.mean([np.mean(s[lab == c] == c) for c in (0, 1)])) if both else np.nan
            for k in ("fidelity_fit", "rule_length", "tree_depth", "n_internal_nodes", "neighbourhood_size", "score"):
                if k in r:
                    row["fid_fit" if k == "fidelity_fit" else ("lime_r2" if k == "score" else k)] = r[k]
        for k in ("expanded", "exhausted", "weights_fallback"):
            if k in r:
                row[k] = bool(r[k])
        rows.append(row)
    return rows, ev


def transfer_rows(meta_c: dict, rec_c: list[dict], meta_o: dict, rec_o: list[dict]) -> list[dict]:
    """Surrogates fitted under context C scored against f(.; C') on the same E."""
    where = f"dataset {meta_c['dataset_id']} seed {meta_c['seed']} {meta_c['context']} -> {meta_o['context']}"
    ev_c = {r["query"]: r for r in rec_c if r["record"] == "evaluation"}
    ev_o = {r["query"]: r for r in rec_o if r["record"] == "evaluation"}
    if set(ev_c) != set(ev_o) or any(ev_c[q]["e_index"] != ev_o[q]["e_index"] for q in ev_c):
        raise ChunkError(f"{where}: the two contexts did not score the same evaluation rows")
    out = []
    for r in (r for r in rec_c if r["record"] == "explanation" and r["explained"]):
        q = r["query"]
        p_c, p_o = np.asarray(ev_c[q]["p_e"]), np.asarray(ev_o[q]["p_e"])
        y_c, y_o, s = (p_c >= 0.5).astype(int), (p_o >= 0.5).astype(int), np.asarray(r["s_e"])
        flip = y_c != y_o
        fid_c, fid_o, delta = float(np.mean(s == y_c)), float(np.mean(s == y_o)), float(flip.mean())
        a = float(np.mean(s[flip] == y_c[flip])) if flip.any() else np.nan
        bound = float(np.mean(np.abs(p_c - 0.5) <= np.abs(p_o - p_c)))
        residual = (fid_c - fid_o) - (delta * (2 * a - 1) if flip.any() else 0.0)
        if abs(residual) > IDENTITY_TOL or delta > bound + IDENTITY_TOL:
            raise ChunkError(f"{where}: {r['method']} query {q}: identity residual {residual:.2e} or delta {delta} "
                             f"above the margin bound {bound}; this is a defect of the code")
        out.append({"dataset_id": meta_c["dataset_id"], "seed": meta_c["seed"], "from": meta_c["context"],
                    "to": meta_o["context"], "method": r["method"], "query": q, "fid_from": fid_c, "fid_to": fid_o,
                    "delta": delta, "a": a, "tightness": 2 * a - 1 if flip.any() else np.nan,
                    "margin_bound": bound, "margin_slack": bound - delta})
    return out


def weight_shap_rows(meta: dict, rec: list[dict], rq1_meta: dict, rq1_rec: list[dict]) -> list[dict]:
    """Spearman between V2's local weights and |phi| of RQ1 on the same context and query (RQ1's
    first context of the same size); refuses when the contexts or queries are not the same."""
    from scipy.stats import spearmanr
    where = f"dataset {meta['dataset_id']} seed {meta['seed']} {meta['context']}"
    c2 = next(r for r in rec if r["record"] == "context")
    c1 = next((r for r in rq1_rec if r["record"] == "context" and r["m"] == 0), None)
    if c1 is None or c1["index_sha256"] != c2["index_sha256"]:
        raise ChunkError(f"{where}: RQ1's first context is not this context")
    if rq1_meta["query_test_index"] != meta["query_test_index"]:
        raise ChunkError(f"{where}: RQ1's queries are not these queries")
    phi = {r["query"]: np.abs(np.asarray(r["phi"])) for r in rq1_rec if r["record"] == "explanation" and r["m"] == 0}
    out = []
    for r in (r for r in rec if r["record"] == "explanation" and r["method"] == "V2"):
        w = np.asarray(r["weights"]); p = phi[r["query"]]
        rho = spearmanr(w, p).statistic if np.ptp(w) > 0 and np.ptp(p) > 0 else np.nan
        out.append({"dataset_id": meta["dataset_id"], "seed": meta["seed"], "context": meta["context"],
                    "query": r["query"], "spearman_weights_abs_phi": float(rho), "shapley": rq1_meta["shapley"]})
    return out
