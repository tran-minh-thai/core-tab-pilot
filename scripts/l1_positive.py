"""
Positive check of the first-order law: the registered RQ1 tests of the law run on two models
that satisfy (A0) by construction (src/l1_models.py: Nadaraya-Watson attention and mean-loss
logistic regression), in the TabPFN campaign's setting.

Setting, the same as the TabPFN campaign (src/rq1.py):
  - the 7 locked datasets, seeds 11, 22, 33, the same 70/30 split and the same 30 queries;
  - the same contexts: drawn with the campaign's random stream per (seed, dataset, condition),
    so a context equals the TabPFN context of the same chunk (checked against the index
    checksums of the campaign's chunks by `analyze`);
  - conditions size-0.25, size-0.50, size-0.80 and bootstrap-1.00, M = 10, on every dataset
    (the TabPFN campaign ran bootstrap-1.00 on two datasets only); no class-ratio design;
  - baseline: mean of a numeric column, mode of a categorical one, over the context;
  - Shapley values EXACT on every dataset, d = 20 included (the two models are cheap enough to
    score all 2^d coalitions; the coalitions go through the model in blocks of BLOCK rows), so
    there is no explainer noise. The TabPFN campaign used shapiq with a budget of 2048 on the
    three datasets with d > 10.

Decision rules, fixed in this file before any of its results exists:
  (A0)  scripts/duplication_check.py, unchanged: the first context of the reference size and
        four variants (permuted, doubled, half_doubled, other), thresholds 0.01 and 0.1, decided
        on the Shapley vectors (exact everywhere here), under the registered rule
        (duplication_check.verdict) and the revised one (report_numbers.a0_revised), per dataset
        and seed. A dataset passes (A0) when its registered verdict is "invariant" in all three
        seeds; under both rules "invariant" means the same thing.
  L1a   src/rq1_hypotheses.first_order_law on the datasets that pass (A0) and have
        D(0.25) > D(0.5) > D(0.8) (D = mean Kendall distance over seeds and queries):
        one-sided sign test that R is below the midpoint of 2(sqrt3 - 1) and 8/3. The two models'
        p-values are adjusted together by Holm; the law is supported for a model when its
        adjusted p-value is at most ALPHA = 0.05. With 7 datasets the smallest p is 1/128.
  L1b   D(bootstrap-1.00) / D(size-0.50) per dataset: descriptive, as registered (no rule).
  Also reported: D per condition, R and the exponent alpha (R = R_alpha) per dataset, the mean
  and standard deviation (ddof 1) over the seeds of the per-seed values, the logistic fits that
  did not reach the gradient tolerance, and the bandwidths.

Output: results-invariant/l1_positive/<model>/<dataset>/seed<seed>/<condition>.jsonl (+ .done.json,
the RQ1 chunk format), a0_<model>_s<seed>.json, analysis.json. No timings there: the seconds per
chunk of this machine go to results-probe/l1_positive_timing.jsonl (not citable).

    python -m scripts.l1_positive run --models nw logreg
    python -m scripts.l1_positive a0
    python -m scripts.l1_positive analyze
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import sys
import time

import numpy as np

import config as C
from src import rq1 as R
from src.exact_shapley import baseline_values, coalition_masks, shapley_from_game_values
from src.l1_models import PoolModel

ROOT = f"{C.INVARIANT_DIR}/l1_positive"
TIMING = "results-probe/l1_positive_timing.jsonl"
MODELS = PoolModel.KINDS
CONDITIONS = (R.Condition("size-0.25", "size", 0.25), R.Condition("size-0.50", "size", 0.5),
              R.Condition("size-0.80", "size", 0.8), R.Condition("bootstrap-1.00", "bootstrap", 1.0))
SIZE_NAMES, FRACS, REFERENCE, BOOTSTRAP = ["size-0.25", "size-0.50", "size-0.80"], (0.25, 0.5, 0.8), "size-0.50", "bootstrap-1.00"
ALPHA = 0.05
BLOCK = 1 << 16
TABPFN_ROOT = f"{C.RQ1_RESULTS_DIR}/rq1_M{C.RQ1_M}_nq{C.RQ1_N_QUERIES}"
_MASKS = {}


def exact_phi(est, base, queries, block: int = BLOCK):
    """Exact Shapley values and f(x) of every query: all 2^d coalitions, scored in blocks."""
    queries = np.atleast_2d(np.asarray(queries, dtype=float))
    d = len(base)
    if d not in _MASKS:
        _MASKS[d] = coalition_masks(d)
    masks = _MASKS[d]
    values = np.empty((len(queries), 2 ** d))
    for q, x in enumerate(queries):
        for s in range(0, 2 ** d, block):
            values[q, s:s + block] = R.positive_proba(est, np.where(masks[s:s + block], x, base))
    phi = shapley_from_game_values(values, d)
    gap = float(np.abs(phi.sum(axis=1) - (values[:, -1] - values[:, 0])).max())
    if gap > R.EFFICIENCY_TOL:
        raise RuntimeError(f"Shapley efficiency violated by {gap:.3e}")
    return phi, values[:, -1]


def query_index(seed: int, n_test: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(n_test, size=min(C.RQ1_N_QUERIES, n_test), replace=False)


def fit_info(est) -> dict:
    return ({"converged": bool(est.converged_), "newton_iterations": int(est.n_iter_)}
            if hasattr(est, "converged_") else {})


def run_chunk(pm: PoolModel, cond, X_pool, y_pool, queries, categorical, seed: int, did: int,
              M: int = C.RQ1_M) -> list[dict]:
    records = []
    for m, (X_c, y_c, idx) in enumerate(R.draw_contexts(X_pool, y_pool, cond, M, R.condition_rng(seed, did, cond.name))):
        est = pm.fit_estimator(X_c, y_c)
        base = baseline_values(X_c, categorical)
        rec = R._context_record(m, X_c, y_c, idx, categorical, len(X_pool), base, None)
        records.append({**rec, **fit_info(est)})
        phi, prob = exact_phi(est, base, queries)
        for q in range(len(queries)):
            records.append({"record": "explanation", "m": m, "query": q, "phi": phi[q].tolist(),
                            "prob": float(prob[q]), "label": int(prob[q] >= 0.5)})
    return records


def _loader():
    from scripts.run_rq1 import LOCK, make_loader
    locked = {d["id"]: d for d in json.load(open(LOCK))["datasets"]}
    return locked, make_loader(locked)


def _code() -> dict:
    from tools.run_manifest import code_hash, git_state
    g = git_state()
    return {"code_sha256": code_hash()["code_sha256"], "commit": g["commit"], "tree": g["tree"]}


def cmd_run(args) -> int:
    locked, load = _loader()
    code = _code()
    ids = args.datasets or list(locked)
    os.makedirs(os.path.dirname(TIMING), exist_ok=True)
    for did in ids:
        for seed in args.seeds:
            sha, X_pool, y_pool, X_test, categorical = load(did, seed)
            q_idx = query_index(seed, len(X_test))
            for kind in args.models:
                pm = PoolModel(kind, X_pool, categorical)
                root = f"{ROOT}/{kind}"
                for cond in CONDITIONS:
                    if R.chunk_status(root, did, seed, cond.name, sha, code["code_sha256"]) == "done":
                        continue
                    t0 = time.time()
                    records = run_chunk(pm, cond, X_pool, y_pool, X_test[q_idx], categorical, seed, did)
                    meta = {"dataset_id": did, "seed": seed, "condition": cond.name, "kind": cond.kind,
                            "frac": cond.frac, "scale": cond.scale, "M": C.RQ1_M, "n_queries": int(len(q_idx)),
                            "query_test_index": [int(v) for v in q_idx], "d": int(X_pool.shape[1]),
                            "pool": int(len(y_pool)), "categorical": list(categorical or []),
                            "shapley": "exact", "cross_terms": False, "table_sha256": sha,
                            "model_description": pm.describe(), **code}
                    path = R.write_chunk(root, did, seed, cond.name, records, meta)
                    with open(TIMING, "a") as f:
                        f.write(json.dumps({"model": kind, "dataset_id": did, "seed": seed, "condition": cond.name,
                                            "seconds": round(time.time() - t0, 3), "commit": code["commit"],
                                            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}) + "\n")
                    print(f"{path} ({time.time() - t0:.1f} s)", flush=True)
    return 0


def a0_check(pm: PoolModel, X_pool, y_pool, X_queries, categorical, seed: int, did: int) -> dict:
    """scripts/duplication_check.check_dataset with this model and exact Shapley values on every d."""
    from scripts import duplication_check as DC
    from scripts.report_numbers import a0_revised
    ref = R.Condition(R.reference_name(C.RQ1_REFERENCE_SIZE), "size", C.RQ1_REFERENCE_SIZE)
    (X_c, y_c, _), (X_o, y_o, _) = R.draw_contexts(X_pool, y_pool, ref, 2, R.condition_rng(seed, did, ref.name))
    fits = {"C": (X_c, y_c), **DC.variants(X_c, y_c, X_o, y_o, np.random.default_rng([seed, did, 7]))}
    prob, phi, info = {}, {}, {}
    for name, (X, y) in fits.items():
        est = pm.fit_estimator(X, y)
        info[name] = fit_info(est)
        phi[name], prob[name] = exact_phi(est, baseline_values(X, categorical), X_queries)
    out = {"context_rows": int(len(y_c)), "exact": True, "n_queries": int(len(X_queries)), "fits": info}
    for quantity, values in (("prob", prob), ("phi", phi)):
        stats = {}
        for v in DC.VARIANTS:
            dq = DC._per_query(values["C"], values[v])
            stats[v] = {"max": float(dq.max()), "median": float(np.median(dq))}
            if quantity == "phi":
                stats[v]["queries_with_another_ranking"] = int((DC._ranking(values[v]) != DC._ranking(values["C"])).any(axis=1).sum())
        out[quantity] = {"stats": stats, **DC.verdict(stats)}
        if "ratios" in out[quantity]:
            out[quantity]["status_revised"] = a0_revised(out[quantity]["ratios"])
    out["decided_on"] = "phi"
    out["status"] = out["phi"]["status"]
    out["status_revised"] = out["phi"].get("status_revised")
    return out


def cmd_a0(args) -> int:
    locked, load = _loader()
    code = _code()
    from scripts import duplication_check as DC
    os.makedirs(ROOT, exist_ok=True)
    for kind in args.models:
        for seed in args.seeds:
            res = {"model": kind, "seed": seed, "n_queries": C.RQ1_N_QUERIES, "invariance_ratio": DC.INVARIANCE_RATIO,
                   "discrimination_ratio": DC.DISCRIMINATION_RATIO, **code, "datasets": {}}
            for did in (args.datasets or list(locked)):
                sha, X_pool, y_pool, X_test, categorical = load(did, seed)
                pm = PoolModel(kind, X_pool, categorical)
                r = a0_check(pm, X_pool, y_pool, X_test[query_index(seed, len(X_test))], categorical, seed, did)
                r.update(table_sha256=sha, model_description=pm.describe())
                res["datasets"][str(did)] = r
                print(f"{kind} s{seed} {did:>6} {r['status']:<14} revised {r['status_revised']:<10} "
                      + ", ".join(f"{k} {v:.2e}" for k, v in r["phi"].get("ratios", {}).items()), flush=True)
            path = f"{ROOT}/a0_{kind}_s{seed}.json"
            with open(path, "w", newline="\n") as f:
                json.dump(res, f, indent=1)
            print(f"-> {path}")
    return 0


# ---------- analysis ----------

def _seed_values(rows, did, seed):
    from src.rq1_hypotheses import _r_law
    from scipy.optimize import brentq
    D = {}
    for c in SIZE_NAMES + [BOOTSTRAP]:
        v = [r["kendall_distance"] for r in rows if r["dataset_id"] == did and r["seed"] == seed and r["condition"] == c]
        D[c] = float(np.mean(v)) if v else float("nan")
    x = [(1 - f) / f for f in FRACS]
    d = [D[c] for c in SIZE_NAMES]
    R_ = alpha = float("nan")
    if np.all(np.isfinite(d)) and d[0] > d[1] > d[2]:
        R_ = (d[0] - d[1]) / (d[1] - d[2])
        lo, hi = 1e-3, 5.0
        if (_r_law(lo, x) - R_) * (_r_law(hi, x) - R_) < 0:
            alpha = brentq(lambda a: _r_law(a, x) - R_, lo, hi)
    return {**D, "R": R_, "alpha": alpha, "boot_ratio": D[BOOTSTRAP] / D[REFERENCE] if D[REFERENCE] > 0 else float("nan")}


def _mean_sd(vals):
    v = np.array([x for x in vals if np.isfinite(x)], dtype=float)
    return {"mean": float(v.mean()) if v.size else None, "sd": float(v.std(ddof=1)) if v.size > 1 else None,
            "n_seeds": int(v.size)}


def context_match(model_root, did, seed, cond) -> dict:
    """Index checksums of this chunk's contexts against the TabPFN chunk of the same name."""
    from src.rq1_analysis import read_chunk
    tab = R.chunk_paths(TABPFN_ROOT, did, seed, cond)[1]
    if not os.path.exists(tab):
        return {"compared": 0}
    _, mine = read_chunk(model_root, did, seed, cond)
    tmeta, theirs = read_chunk(TABPFN_ROOT, did, seed, cond)
    a = {r["m"]: r["index_sha256"] for r in mine if r["record"] == "context"}
    b = {r["m"]: r["index_sha256"] for r in theirs if r["record"] == "context"}
    mmeta = json.load(open(R.chunk_paths(model_root, did, seed, cond)[1]))
    return {"compared": len(b), "equal": sum(a.get(m) == h for m, h in b.items()),
            "queries_equal": mmeta["query_test_index"] == tmeta["query_test_index"]}


def analyze_model(kind, ids, seeds, a0) -> dict:
    from src.rq1_analysis import chunk_rows, read_chunk
    from src.rq1_hypotheses import first_order_law
    root = f"{ROOT}/{kind}"
    rows, nonconv, fits, match = [], 0, 0, {"compared": 0, "equal": 0, "chunks_queries_equal": 0, "chunks_compared": 0}
    for did in ids:
        for seed in seeds:
            for cond in CONDITIONS:
                meta, recs = read_chunk(root, did, seed, cond.name)
                rows += chunk_rows(meta, recs)
                ctx = [r for r in recs if r["record"] == "context"]
                if kind == "logreg":
                    fits += len(ctx); nonconv += sum(not r["converged"] for r in ctx)
                mm = context_match(root, did, seed, cond.name)
                if mm["compared"]:
                    match["compared"] += mm["compared"]; match["equal"] += mm["equal"]
                    match["chunks_compared"] += 1; match["chunks_queries_equal"] += int(mm["queries_equal"])
    passing = [d for d in ids if all(a0[seed]["datasets"][str(d)]["status"] == "invariant" for seed in seeds)]
    l1 = first_order_law([r for r in rows if r["dataset_id"] in passing], *SIZE_NAMES, FRACS, BOOTSTRAP)
    l1_all = first_order_law(rows, *SIZE_NAMES, FRACS, BOOTSTRAP)
    per = {}
    for did in ids:
        sv = {s: _seed_values(rows, did, s) for s in seeds}
        per[str(did)] = {"per_seed": {str(s): v for s, v in sv.items()},
                         **{k: _mean_sd([sv[s][k] for s in seeds]) for k in SIZE_NAMES + [BOOTSTRAP, "R", "alpha", "boot_ratio"]}}
    a0_summary = {str(s): {d: {"registered": a0[s]["datasets"][d]["status"], "revised": a0[s]["datasets"][d]["status_revised"]}
                           for d in a0[s]["datasets"]} for s in seeds}
    return {"model": kind, "a0_passing": passing, "a0": a0_summary, "L1": l1, "L1_all_datasets": l1_all,
            "per_dataset": per, "context_match": match,
            "logistic_fits": {"fits": fits, "not_converged": nonconv} if kind == "logreg" else None,
            "bandwidth_h": {str(d): {str(s): json.load(open(R.chunk_paths(root, d, s, REFERENCE)[1]))["model_description"]["bandwidth_h"]
                                     for s in seeds} for d in ids} if kind == "nw" else None}


def cmd_analyze(args) -> int:
    from src.rq1_hypotheses import holm
    locked, _ = _loader()
    ids, seeds = args.datasets or list(locked), list(args.seeds)
    out = {"alpha": ALPHA, **_code(), "models": {}}
    for kind in args.models:
        a0 = {s: json.load(open(f"{ROOT}/a0_{kind}_s{s}.json")) for s in seeds}
        out["models"][kind] = analyze_model(kind, ids, seeds, a0)
    ps = {k: v["L1"]["p"] for k, v in out["models"].items() if v["L1"]["p"] is not None}
    adj = holm(ps)
    for k, v in out["models"].items():
        v["L1"]["p_holm"] = adj.get(k)
        v["L1"]["supported_holm"] = bool(adj.get(k) is not None and adj[k] <= ALPHA)
        L = v["L1"]
        print(f"{k}: A0 pass {len(v['a0_passing'])}/{len(ids)}; L1a eligible {L['eligible']}, nearer sqrt law "
              f"{L['nearer_sqrt_law']}, p {L['p']}, Holm {L['p_holm']}, supported {L['supported_holm']}; "
              f"contexts equal {v['context_match']['equal']}/{v['context_match']['compared']}")
    path = f"{ROOT}/analysis.json"
    with open(path, "w", newline="\n") as f:
        json.dump(out, f, indent=1, default=float)
    print(f"-> {path}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["run", "a0", "analyze"])
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--datasets", type=int, nargs="*")
    ap.add_argument("--seeds", type=int, nargs="*", default=list(C.RQ1_SEEDS))
    args = ap.parse_args(argv)
    return {"run": cmd_run, "a0": cmd_a0, "analyze": cmd_analyze}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
