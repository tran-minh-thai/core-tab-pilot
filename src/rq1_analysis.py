"""
Per-query measures of the RQ1 chunks, with the integrity checks that must pass before any of them
is used. Everything is recomputed from the raw records (Shapley vectors, probabilities, context
statistics); nothing is taken from a summary written by the runner.

Integrity, per chunk (a failure raises ChunkError; nothing is silently skipped):
  - the JSONL file has the checksum and the record counts its .done.json declares;
  - M contexts, and M explanations for every query of the chunk;
  - for a TabPFN run, every context's model treated exactly the declared columns as categorical;
  - where decomposition terms exist, each (context m >= 1, query) has both terms, of length d and
    finite. That the two parts add up to phi_m - phi_0 is an identity of decompose() and is not
    a check; the terms themselves were checked when computed (Shapley efficiency in the runner).

Per query of a context-drawing chunk (size, ratio, bootstrap):
  W, instability = 1 - W, rho_bar  Kendall's W and mean pairwise Spearman over the M rankings of |phi|
  jaccard_k, jaccard             top-k Jaccard with k = min(5, d - 1)
  kendall_distance               mean fraction of feature pairs that two contexts order oppositely
  cosine_dispersion              spread of the M attribution vectors
  flip_rate, prob_std, confidence prediction control over the same M contexts
  n_same_label, rho_bar_same_label  mean pairwise Spearman over the contexts whose label is the
                                 majority label (NaN if < 2). Not Kendall's W: W over fewer contexts
                                 has a larger expected value (1/M under random rankings), so it would
                                 not be comparable with W over all M; rho_bar does not depend on M
  model_sq, baseline_sq, share_model  (chunks with decomposition terms) sums over m >= 1 of the squared
                                 norms of the model part and the baseline part of phi_m - phi_0, and
                                 model_sq / (model_sq + baseline_sq)
Per query of an explainer chunk: W_explainer and rho_bar_explainer over the K explainer runs.
Per context-drawing chunk, summed over its queries (chunk_discordance): the rank disagreement split
by feature pair, i.e. how many pairs of contexts order the two features' |phi| in opposite strict
directions, with the share of the chunk total. Two columns that carry the same information get
near-equal attributions, so their order is decided by the model's asymmetry and shows up here.
"""
from __future__ import annotations
import hashlib
import json
import os

import numpy as np

from src import metrics as MT
from src.rq1 import chunk_paths, decompose

class ChunkError(RuntimeError):
    """A chunk that cannot be used as it stands."""


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_chunk(root: str, did: int, seed: int, cond: str) -> tuple[dict, list[dict]]:
    data_path, done_path = chunk_paths(root, did, seed, cond)
    if not os.path.exists(done_path):
        raise ChunkError(f"{done_path} does not exist: the chunk is missing or unfinished")
    meta = json.load(open(done_path))
    if not os.path.exists(data_path):
        raise ChunkError(f"{data_path} does not exist, although {done_path} does")
    if _sha256(data_path) != meta["jsonl_sha256"]:
        raise ChunkError(f"{data_path} does not match the checksum in {done_path}")
    records = [json.loads(line) for line in open(data_path)]
    counts = {}
    for r in records:
        counts[r["record"]] = counts.get(r["record"], 0) + 1
    if counts != meta["records"]:
        raise ChunkError(f"{data_path}: record counts {counts} differ from {meta['records']} in {done_path}")
    return meta, records


def _k(d: int) -> int:
    return max(1, min(5, d - 1))


def _where(meta: dict) -> str:
    return f"dataset {meta['dataset_id']} seed {meta['seed']} {meta['condition']}"


def _context_explanations(meta: dict, records: list[dict], where: str) -> tuple[np.ndarray, np.ndarray]:
    """phi (M, queries, d) and prob (M, queries) of a context-drawing chunk, all present."""
    M, nq, d = meta["M"], meta["n_queries"], meta["d"]
    n_contexts = sum(1 for r in records if r["record"] == "context")
    if n_contexts != M:
        raise ChunkError(f"{where}: {n_contexts} contexts, expected {M}")
    phi = np.full((M, nq, d), np.nan)
    prob = np.full((M, nq), np.nan)
    for r in (r for r in records if r["record"] == "explanation"):
        phi[r["m"], r["query"]] = r["phi"]
        prob[r["m"], r["query"]] = r["prob"]
    if np.isnan(phi).any() or np.isnan(prob).any():
        raise ChunkError(f"{where}: some (context, query) pairs have no explanation")
    return phi, prob


def chunk_discordance(meta: dict, records: list[dict]) -> list[dict]:
    """Rank disagreement of a context-drawing chunk split by feature pair, summed over its
    queries: one row per pair (i, j) with its count, the chunk total and its share."""
    if meta["kind"] == "explainer":
        return []
    phi, _ = _context_explanations(meta, records, _where(meta))
    counts = sum(MT.discordance_by_pair(phi[:, q, :]) for q in range(meta["n_queries"]))
    total = int(counts.sum())
    d = meta["d"]
    return [{"dataset_id": meta["dataset_id"], "seed": meta["seed"], "condition": meta["condition"],
             "kind": meta["kind"], "d": d, "feature_i": i, "feature_j": j, "discordant": int(counts[i, j]),
             "total": total, "share": counts[i, j] / total if total else np.nan,
             "uniform_share": 2 / (d * (d - 1))}
            for i in range(d) for j in range(i + 1, d)]


def chunk_rows(meta: dict, records: list[dict]) -> list[dict]:
    """Per-query rows of one chunk, after its integrity checks."""
    where = _where(meta)
    M, nq, d = meta["M"], meta["n_queries"], meta["d"]
    declared = list(meta.get("categorical") or [])
    contexts = [r for r in records if r["record"] == "context"]
    typing = [r.get("model_categorical") for r in contexts]
    if any(t is not None and list(t) != declared for t in typing):
        bad = sum(1 for t in typing if t is not None and list(t) != declared)
        raise ChunkError(f"{where}: in {bad}/{len(typing)} contexts the model's categorical columns differ "
                         f"from the declared {declared}")
    base = {"dataset_id": meta["dataset_id"], "seed": meta["seed"], "condition": meta["condition"],
            "kind": meta["kind"], "d": d, "shapley": meta["shapley"]}

    if meta["kind"] == "explainer":
        runs = {}
        for r in (r for r in records if r["record"] == "explainer"):
            runs.setdefault(r["query"], []).append(r["phi"])
        if sorted(runs) != list(range(nq)) or any(len(v) != M for v in runs.values()):
            raise ChunkError(f"{where}: expected {M} explainer runs for each of {nq} queries")
        return [{**base, "query": q, "M_used": M, "W_explainer": MT.kendalls_w(np.array(runs[q])),
                 "rho_bar_explainer": MT.mean_pairwise_spearman(np.array(runs[q]))} for q in range(nq)]

    phi, prob = _context_explanations(meta, records, where)
    cross ={(r["m"], r["query"]): r for r in records if r["record"] == "cross"}
    if meta.get("cross_terms") and len(cross) != (M - 1) * nq:
        raise ChunkError(f"{where}: {len(cross)} decomposition records, expected {(M - 1) * nq}")

    rows = []
    for q in range(nq):
        a, p = phi[:, q, :], prob[:, q]
        pred = MT.prediction_instability(p)
        labels = (p >= 0.5).astype(int)
        majority = int(np.round(labels.mean()))
        same = labels == majority
        w = MT.kendalls_w(a)
        row = {**base, "query": q, "M_used": M, "W": w, "instability": 1 - w if np.isfinite(w) else np.nan,
               "rho_bar": MT.mean_pairwise_spearman(a), "jaccard_k": _k(d), "jaccard": MT.top_k_jaccard(a, _k(d)),
               "kendall_distance": MT.kendall_distance(a),
               "cosine_dispersion": MT.cosine_dispersion(a), "flip_rate": pred["flip_rate"],
               "prob_std": pred["prob_std"], "confidence": pred["confidence"],
               "n_same_label": int(same.sum()),
               "rho_bar_same_label": MT.mean_pairwise_spearman(a[same]) if same.sum() >= 2 else np.nan}
        if cross:
            model_sq = base_sq = 0.0
            for m in range(1, M):
                c = cross.get((m, q))
                terms = [np.asarray(c[k], dtype=float) for k in ("phi_m_base0", "phi_0_basem")] if c else []
                if len(terms) != 2 or any(t.shape != (d,) or not np.isfinite(t).all() for t in terms):
                    raise ChunkError(f"{where}: decomposition record for context {m}, query {q} is missing, "
                                     f"not of length {d}, or not finite")
                model, base_part = decompose(a[0], a[m], *terms)
                model_sq += float(model @ model); base_sq += float(base_part @ base_part)
            total = model_sq + base_sq
            row.update(model_sq=model_sq, baseline_sq=base_sq,
                       share_model=model_sq / total if total > 0 else np.nan)
        rows.append(row)
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Per (dataset, condition): means and medians over every seed and query, with denominators."""
    groups = {}
    for r in rows:
        groups.setdefault((r["dataset_id"], r["condition"]), []).append(r)
    out = []
    for (did, cond), rs in sorted(groups.items()):
        s = {"dataset_id": did, "condition": cond, "kind": rs[0]["kind"], "shapley": rs[0]["shapley"],
             "n_rows": len(rs), "seeds": sorted({r["seed"] for r in rs})}
        for key in ("instability", "rho_bar", "jaccard", "kendall_distance", "cosine_dispersion", "flip_rate", "prob_std",
                    "rho_bar_same_label", "share_model", "W_explainer", "rho_bar_explainer"):
            vals = np.array([r[key] for r in rs if key in r], dtype=float)
            finite = vals[np.isfinite(vals)]
            if vals.size:
                s[f"{key}_n"] = int(finite.size)
                s[f"{key}_mean"] = float(finite.mean()) if finite.size else float("nan")
                s[f"{key}_median"] = float(np.median(finite)) if finite.size else float("nan")
        out.append(s)
    return out
