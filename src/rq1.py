"""
RQ1 core: how the Shapley explanations of TabPFN change across context sets.

Work is split into chunks (dataset, seed, condition). Each chunk is written to its own JSONL
file and marked complete by a .done.json written last, holding the checksum of that file, of
the dataset table and of the code; an interrupted run resumes by skipping complete chunks and
refuses to mix chunks made from other data or other code. A condition is one level of one
context transformation:

  size-<f>       M stratified contexts of |C| = f * pool, drawn without replacement; the level
                 at the reference size is also the resampling scenario (variation at fixed size)
  ratio-<k>x     M contexts of |C| = reference size * pool whose minority share is k times the
                 pool's, drawn without replacement within each class
  explainer      (approximate-Shapley datasets only) the first context of the reference size,
                 explained K = M times with different explainer seeds: the explainer's own noise
  bootstrap-1.00 (selected datasets) M stratified bootstrap contexts of the full pool size: the
                 membership, the number of distinct rows and repeated rows change together

One TabPFN fit per context explains every query. With d <= exact_max_d the Shapley values are
exact (every coalition of every query scored in one predict call); otherwise the official
imputation adapter approximates them query by query. Records, one JSON object per line:

  context      m, size, class counts, distinct-row fraction, baseline, checksum of row indices
  explanation  m, query, phi, prob (positive class), label
  cross        (exact datasets, m >= 1) phi of f_m under the baseline of context 0 and phi of
               f_0 under the baseline of context m: the terms of decompose(); each costs one
               predict call of the size of an ordinary explanation
  explainer    k, query, phi
"""
from __future__ import annotations
import hashlib
import json
import os
import time
import zlib
from dataclasses import dataclass

import numpy as np

from src.context import class_ratio_context, resample_context
from src.exact_shapley import baseline_values, coalition_masks, rows_with_baseline, shapley_from_game_values
from src.models import model_categorical

EFFICIENCY_TOL = 1e-8


@dataclass(frozen=True)
class Condition:
    name: str
    kind: str              # "size" | "ratio" | "explainer"
    frac: float
    scale: float = 1.0


def plan_conditions(size_levels, reference_size, ratio_levels, exact: bool,
                    bootstrap: bool = False) -> list[Condition]:
    if reference_size not in size_levels:
        raise ValueError(f"the reference size {reference_size} must be one of the size levels {size_levels}")
    conds = [Condition(f"size-{f:.2f}", "size", f) for f in size_levels]
    conds += [Condition(f"ratio-{k:.2f}x", "ratio", reference_size, k) for k in ratio_levels]
    if bootstrap:
        conds.append(Condition("bootstrap-1.00", "bootstrap", 1.0))
    if not exact:
        conds.append(Condition("explainer", "explainer", reference_size))
    return conds


def reference_name(reference_size: float) -> str:
    return f"size-{reference_size:.2f}"


def wants_cross_terms(cond: Condition, mode: str, reference: str | None) -> bool:
    """Whether a chunk records the decomposition terms: in every context-drawing condition
    ("all"), at the reference size only ("reference"), or nowhere ("none")."""
    if mode == "none" or cond.kind == "explainer":
        return False
    if mode == "all":
        return True
    if mode == "reference":
        if reference is None:
            raise ValueError("cross terms at the reference size need the reference condition name")
        return cond.name == reference
    raise ValueError(f"unknown cross-term mode {mode!r}")


def decompose(phi_00, phi_mm, phi_m0, phi_0m):
    """Split phi(f_m, b_m) - phi(f_0, b_0) into a model part and a baseline part, averaged over
    the two orders of change (the two-factor Shapley split), where phi_ab = phi(f_a, b_b):

        model    = ((phi_m0 - phi_00) + (phi_mm - phi_0m)) / 2
        baseline = ((phi_0m - phi_00) + (phi_mm - phi_m0)) / 2

    The two parts add up to phi_mm - phi_00 exactly."""
    phi_00, phi_mm, phi_m0, phi_0m = (np.asarray(a, dtype=float) for a in (phi_00, phi_mm, phi_m0, phi_0m))
    return ((phi_m0 - phi_00) + (phi_mm - phi_0m)) / 2, ((phi_0m - phi_00) + (phi_mm - phi_m0)) / 2


def condition_rng(seed: int, did: int, name: str) -> np.random.Generator:
    """One random stream per (seed, dataset, condition), stable across machines and runs."""
    return np.random.default_rng([seed, did, zlib.crc32(name.encode())])


def explainer_seed(seed: int, name: str, m: int, q: int) -> int:
    return zlib.crc32(f"{seed}/{name}/{m}/{q}".encode()) & 0x7FFFFFFF


def draw_contexts(X_pool, y_pool, cond: Condition, M: int, rng) -> list:
    """M contexts (X, y, row indices) for a size, ratio or bootstrap condition."""
    out = []
    for _ in range(M):
        if cond.kind == "size":
            out.append(resample_context(X_pool, y_pool, cond.frac, rng, stratified=True,
                                        bootstrap=False, return_index=True))
        elif cond.kind == "ratio":
            out.append(class_ratio_context(X_pool, y_pool, cond.frac, cond.scale, rng, return_index=True))
        elif cond.kind == "bootstrap":
            out.append(resample_context(X_pool, y_pool, cond.frac, rng, stratified=True,
                                        bootstrap=True, return_index=True))
        else:
            raise ValueError(f"no contexts are drawn for a condition of kind {cond.kind!r}")
    return out


def positive_proba(est, Z) -> np.ndarray:
    classes = list(getattr(est, "classes_", [0, 1]))
    if sorted(classes) != [0, 1]:
        raise ValueError(f"expected a binary model fitted on labels 0 and 1, got classes {classes}")
    return np.asarray(est.predict_proba(np.asarray(Z, dtype=float))[:, classes.index(1)], dtype=float)


def _exact_phi(est, base, queries):
    """Exact Shapley values and f(x) for every query, from one predict call."""
    queries = np.atleast_2d(queries)
    d = len(base)
    values = positive_proba(est, rows_with_baseline(base, queries)).reshape(len(queries), 2 ** d)
    phi = shapley_from_game_values(values, d)
    gap = float(np.abs(phi.sum(axis=1) - (values[:, -1] - values[:, 0])).max())
    if gap > EFFICIENCY_TOL:
        raise RuntimeError(f"Shapley efficiency violated by {gap:.3e}")
    return phi, values[:, -1]


# Rows scored per predict call by the active-feature path. The rows of a call are scored independently
# of each other in float32 (results/batch_invariance.json), so the block size changes no value; 2^16
# keeps every call of the seven datasets' old exact path (at most 30 * 2^10 rows) in one call.
EXACT_BLOCK_ROWS = 1 << 16


def active_features(base, x) -> np.ndarray:
    """Indices j with x_j != b_j. A feature whose query value equals its baseline value is a null
    player of the imputation game (v(S + j) = v(S) for every S, because the two rows are the same
    row), so its Shapley value is exactly 0, and dropping it leaves the others' values unchanged."""
    return np.flatnonzero(np.asarray(x, dtype=float) != np.asarray(base, dtype=float))


def active_coalition_rows(base, queries) -> tuple[np.ndarray, list[np.ndarray]]:
    """Every query under every coalition of its active features only: 2^k_q rows per query, in
    coalition_masks(k_q) order, inactive features at the baseline (equal to the query there)."""
    base = np.asarray(base, dtype=float).ravel()
    parts, active = [], []
    for x in np.atleast_2d(np.asarray(queries, dtype=float)):
        act = active_features(base, x)
        masks = coalition_masks(len(act))
        rows = np.repeat(base[None, :], len(masks), axis=0)
        rows[:, act] = np.where(masks, x[act][None, :], base[act][None, :])
        if not np.array_equal(rows[-1], x):
            # the grand coalition must be the query itself: a feature left out of the active set
            # while it differs from the baseline would make v(N) the value of another row
            raise RuntimeError("the grand-coalition row differs from the query: an active feature was dropped")
        parts.append(rows)
        active.append(act)
    return np.vstack(parts), active


def _exact_phi_active(est, base, queries, block: int = EXACT_BLOCK_ROWS):
    """Exact Shapley values of the imputation game, enumerating only the 2^k coalitions of the k
    features whose query value differs from the baseline; the others get exactly 0. Returns
    (phi, f(x), k per query). The rows are scored in calls of at most `block` rows."""
    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    d = len(base)
    Z, active = active_coalition_rows(base, queries)
    values = np.concatenate([positive_proba(est, Z[i:i + block]) for i in range(0, len(Z), block)])
    phi = np.zeros((len(queries), d))
    prob = np.empty(len(queries))
    off = 0
    for q, act in enumerate(active):
        v = values[off:off + (1 << len(act))]
        off += len(v)
        if len(act):
            phi[q, act] = shapley_from_game_values(v[None, :], len(act))[0]
        prob[q] = v[-1]
        gap = abs(phi[q].sum() - (v[-1] - v[0]))
        if gap > EFFICIENCY_TOL:
            raise RuntimeError(f"Shapley efficiency violated by {gap:.3e} (query {q})")
    if off != len(values):
        raise RuntimeError(f"scored {len(values)} rows, used {off}")
    return phi, prob, [len(a) for a in active]


def run_chunk(cond: Condition, X_pool, y_pool, queries, categorical, M: int, seed: int, did: int,
              model_factory, explainer_factory, exact: bool | str, cross_terms: bool = True) -> list[dict]:
    """All records of one chunk. model_factory(categorical) -> ContextModel;
    explainer_factory(random_state, categorical) -> object with attribute(est, X, y, x).
    exact: False (approximate explainer), True (all 2^d coalitions in one call) or "active"
    (exact, over the coalitions of the features that differ from the baseline; see
    _exact_phi_active). Explanation records of the active path also hold k, the number of
    active features."""
    if exact not in (True, False, "active"):
        raise ValueError(f"exact must be True, False or 'active', got {exact!r}")
    exact_fn = (lambda e, b, qs: _exact_phi_active(e, b, qs)) if exact == "active" else \
               (lambda e, b, qs: (*_exact_phi(e, b, qs), None))
    model = model_factory(categorical)
    records = []
    if cond.kind == "explainer":
        ref = Condition(f"size-{cond.frac:.2f}", "size", cond.frac)
        X_c, y_c, idx = draw_contexts(X_pool, y_pool, ref, 1, condition_rng(seed, did, ref.name))[0]
        est = model.fit_estimator(X_c, y_c)
        records.append(_context_record(0, X_c, y_c, idx, categorical, len(X_pool), est=est))
        for k in range(M):
            for q, x in enumerate(queries):
                expl = explainer_factory(explainer_seed(seed, cond.name, k, q), categorical)
                records.append({"record": "explainer", "k": k, "query": q,
                                "phi": np.asarray(expl.attribute(est, X_c, y_c, x), dtype=float).tolist()})
        return records

    contexts = draw_contexts(X_pool, y_pool, cond, M, condition_rng(seed, did, cond.name))
    est0 = base0 = None
    pending = []                                  # (m, base_m, phi(f_m, b_0)) awaiting phi(f_0, b_m)
    for m, (X_c, y_c, idx) in enumerate(contexts):
        est = model.fit_estimator(X_c, y_c)
        base = baseline_values(X_c, categorical)
        records.append(_context_record(m, X_c, y_c, idx, categorical, len(X_pool), base, est))
        ks = None
        if exact:
            phi, prob, ks = exact_fn(est, base, queries)
            if cross_terms and m == 0:
                est0, base0 = est, base
            elif cross_terms:
                pending.append((m, base, exact_fn(est, base0, queries)[0]))
        else:
            prob = positive_proba(est, queries)
            phi = np.array([explainer_factory(explainer_seed(seed, cond.name, m, q), categorical)
                            .attribute(est, X_c, y_c, x) for q, x in enumerate(queries)], dtype=float)
        for q in range(len(queries)):
            rec = {"record": "explanation", "m": m, "query": q, "phi": phi[q].tolist(),
                   "prob": float(prob[q]), "label": int(prob[q] >= 0.5)}
            if ks is not None:
                rec["k"] = int(ks[q])
            records.append(rec)
    for m, base_m, phi_m0 in pending:             # f_0 under every other baseline; one call each,
        phi_0m = exact_fn(est0, base_m, queries)[0]     # the size of an ordinary explanation call
        for q in range(len(queries)):
            records.append({"record": "cross", "m": m, "query": q,
                            "phi_m_base0": phi_m0[q].tolist(), "phi_0_basem": phi_0m[q].tolist()})
    return records


def _context_record(m, X_c, y_c, idx, categorical, pool_size, base=None, est=None) -> dict:
    counts = np.bincount(np.asarray(idx), minlength=pool_size)
    rec = {"record": "context", "m": m, "size": int(len(idx)),
           "class_counts": [int((np.asarray(y_c) == 0).sum()), int((np.asarray(y_c) == 1).sum())],
           "distinct_fraction": float((counts > 0).sum() / len(idx)),
           "index_sha256": hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()}
    if base is not None:
        rec["baseline"] = np.asarray(base, dtype=float).tolist()
    # The columns the fitted model actually treated as categorical: must equal the declared list
    # in every context, which the analysis checks (None for a stand-in that has no schema).
    rec["model_categorical"] = model_categorical(est) if est is not None else None
    return rec


# ---------- chunk files ----------

def chunk_paths(root: str, did: int, seed: int, cond: str) -> tuple[str, str]:
    stem = os.path.join(root, str(did), f"seed{seed}", cond)
    return stem + ".jsonl", stem + ".done.json"


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def chunk_status(root, did, seed, cond, table_sha256: str, code_sha256: str,
                 allow_mixed_code: bool = False) -> str:
    """'missing', 'done', or 'broken' (a .done.json whose file checksum does not match).
    Raises when a complete chunk was made from other data, or other code unless allowed."""
    data_path, done_path = chunk_paths(root, did, seed, cond)
    if not os.path.exists(done_path):
        return "missing"
    done = json.load(open(done_path))
    if not os.path.exists(data_path) or _file_sha256(data_path) != done["jsonl_sha256"]:
        return "broken"
    if done["table_sha256"] != table_sha256:
        raise SystemExit(f"{data_path} was made from a different table of dataset {did} "
                         f"({done['table_sha256'][:12]} != {table_sha256[:12]}); remove it deliberately")
    if done["code_sha256"] != code_sha256 and not allow_mixed_code:
        raise SystemExit(f"{data_path} was made by other code ({done['code_sha256'][:12]} != "
                         f"{code_sha256[:12]}); rerun it or pass --allow-mixed-code deliberately")
    return "done"


def write_chunk(root, did, seed, cond, records: list[dict], meta: dict) -> str:
    """Write the records, then the .done.json that marks them complete. Returns the file path."""
    data_path, done_path = chunk_paths(root, did, seed, cond)
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    if os.path.exists(done_path):
        os.remove(done_path)                      # a rewrite is incomplete until its marker is back
    tmp = data_path + ".partial"
    with open(tmp, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, data_path)
    kinds = {}
    for r in records:
        kinds[r["record"]] = kinds.get(r["record"], 0) + 1
    with open(done_path, "w") as f:
        json.dump({**meta, "records": kinds, "jsonl_sha256": _file_sha256(data_path)}, f, indent=2)
    return data_path


def run_plan(plan, load, model_factory, explainer_factory, root: str, M: int, n_queries: int,
             exact_max_d: int, code: dict, cross_terms: str = "all", allow_mixed_code: bool = False,
             exact_active: bool = False,
             reference: str | None = None,
             max_minutes: float = 0.0, record_seconds: bool = False, log=print) -> dict:
    """Run every chunk of plan = [(did, seed, Condition)] that is not complete yet.

    load(did, seed) -> (table_sha256, X_pool, y_pool, X_test, categorical). Stops before a new
    chunk once max_minutes (if > 0) have passed. With exact_active every dataset is explained
    exactly through _exact_phi_active, whatever its d. Returns counts of done, run and remaining."""
    start = time.time()
    done = ran = 0
    cache = {}
    for i, (did, seed, cond) in enumerate(plan):
        if (did, seed) not in cache:
            cache.clear()
            cache[(did, seed)] = load(did, seed)
        table_sha, X_pool, y_pool, X_test, categorical = cache[(did, seed)]
        if chunk_status(root, did, seed, cond.name, table_sha, code["code_sha256"], allow_mixed_code) == "done":
            done += 1
            continue
        if max_minutes and (time.time() - start) / 60 >= max_minutes:
            log(f"time budget of {max_minutes} min used: stopping before chunk {i + 1}/{len(plan)}")
            break
        q_idx = np.random.default_rng(seed).choice(len(X_test), size=min(n_queries, len(X_test)), replace=False)
        exact = "active" if exact_active else X_pool.shape[1] <= exact_max_d
        cross = exact and wants_cross_terms(cond, cross_terms, reference)
        t0 = time.time()
        records = run_chunk(cond, X_pool, y_pool, X_test[q_idx], categorical, M, seed, did,
                            model_factory, explainer_factory, exact, cross)
        meta = {"dataset_id": did, "seed": seed, "condition": cond.name, "kind": cond.kind,
                "frac": cond.frac, "scale": cond.scale, "M": M, "n_queries": int(len(q_idx)),
                "query_test_index": [int(v) for v in q_idx], "d": int(X_pool.shape[1]),
                "pool": int(len(y_pool)), "categorical": list(categorical or []),
                "shapley": {"active": "exact-active", True: "exact", False: "approximate"}[exact],
                "cross_terms": bool(cross),
                "table_sha256": table_sha, **code}
        if record_seconds:
            meta["seconds"] = round(time.time() - t0, 3)
        path = write_chunk(root, did, seed, cond.name, records, meta)
        ran += 1
        log(f"[{i + 1}/{len(plan)}] {path}")
    remaining = len(plan) - done - ran
    return {"planned": len(plan), "already_done": done, "ran": ran, "remaining": remaining}
