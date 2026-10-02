"""
Does TabPFN depend on its context only through the empirical distribution of the context rows?

Drawing a context at fraction f from a fixed pool is the same as giving every pool row the weight
1[row in C] / f, but only for a model that sees the context as a distribution: then reordering
the rows or repeating every row changes nothing. Softmax attention over the rows has that
property; whether the whole fitted TabPFN (preprocessing, ensemble) keeps it is measured here.

For every locked dataset, on the first seed, the first context C of the reference size is drawn
exactly as the RQ1 runner draws it, and TabPFN is fitted on C and on four variants:
  permuted      the rows of C in another order          (same distribution)
  doubled       every row of C twice                    (same distribution, twice the rows)
  half_doubled  C plus a second copy of half its rows   (another distribution)
  other         the second context of the same draw     (another context of the same size)
and the predicted probabilities of the RQ1 queries are compared with those of C; with exact
Shapley values (d <= the RQ1 limit) the Shapley vectors are compared too, each variant with its
own baseline as the runner computes it. Per query the difference is the largest absolute one
over the features; a variant that keeps the distribution is summarised by its largest
difference over the queries, a variant that changes it by its median.

Decision rule, fixed before any run (per dataset, on the Shapley vectors when they are exact,
otherwise on the probabilities):
  invariant      permuted and doubled each differ by at most INVARIANCE_RATIO times the median
                 difference of `other`
  discriminates  half_doubled differs by at least DISCRIMINATION_RATIO times that median, so the
                 check can see a change of the distribution; otherwise the dataset is UNTESTED

Writes <results dir>/duplication_check.json (duplication_check_nofp.json with --no-fingerprint,
TabPFN's row-hash column turned off) and its manifest; no timings. Each dataset records the
fingerprint setting TabPFN resolved for its fits.

    python -m scripts.duplication_check
    python -m scripts.duplication_check --datasets 37 1464 --n-queries 10
    python -m scripts.duplication_check --reportable --seed 22     # results/duplication_check_s22.json, T4 only
"""
from __future__ import annotations
import argparse
import json
import os
import sys

import numpy as np

import config as C

INVARIANCE_RATIO = 0.01
DISCRIMINATION_RATIO = 0.1
SAME_DISTRIBUTION = ("permuted", "doubled")
VARIANTS = ("permuted", "doubled", "half_doubled", "other")


def variants(X_c, y_c, X_other, y_other, rng) -> dict:
    n = len(y_c)
    perm = rng.permutation(n)
    half = rng.choice(n, size=n // 2, replace=False)
    return {"permuted": (X_c[perm], y_c[perm]),
            "doubled": (np.concatenate([X_c, X_c]), np.concatenate([y_c, y_c])),
            "half_doubled": (np.concatenate([X_c, X_c[half]]), np.concatenate([y_c, y_c[half]])),
            "other": (X_other, y_other)}


def _per_query(ref: np.ndarray, got: np.ndarray) -> np.ndarray:
    """Largest absolute difference per query (over the features, for Shapley vectors)."""
    diff = np.abs(np.asarray(got, dtype=float) - np.asarray(ref, dtype=float))
    return diff.reshape(len(diff), -1).max(axis=1)


def _ranking(phi: np.ndarray) -> np.ndarray:
    return np.argsort(-np.abs(phi), axis=1, kind="stable")


def verdict(stats: dict) -> dict:
    """Apply the decision rule to {variant: {"max": ..., "median": ...}} of one quantity."""
    ref = stats["other"]["median"]
    if not ref > 0:
        return {"status": "UNTESTED", "reason": "another context changes nothing, so no ratio is defined"}
    ratios = {v: stats[v]["max"] / ref for v in SAME_DISTRIBUTION}
    ratios["half_doubled"] = stats["half_doubled"]["median"] / ref
    if ratios["half_doubled"] < DISCRIMINATION_RATIO:
        status = "UNTESTED"
    elif all(ratios[v] <= INVARIANCE_RATIO for v in SAME_DISTRIBUTION):
        status = "invariant"
    else:
        status = "NOT invariant"
    return {"status": status, "ratios": ratios}


def fit_and_explain(fits: dict, X_queries, categorical, model_factory, exact: bool) -> tuple[dict, dict, dict]:
    """Probabilities and, if exact, Shapley vectors of the queries for every fitted context, each
    context with its own baseline, as the RQ1 runner computes them."""
    from src import rq1 as R
    from src.exact_shapley import baseline_values
    from src.models import resolved_fingerprint
    prob, phi, resolved = {}, {}, {}
    for name, (X, y) in fits.items():
        est = model_factory(categorical).fit_estimator(X, y)
        resolved[name] = resolved_fingerprint(est)
        prob[name] = R.positive_proba(est, X_queries)
        if exact:
            phi[name] = R._exact_phi(est, baseline_values(X, categorical), X_queries)[0]
    return prob, phi, resolved


def check_dataset(X_pool, y_pool, X_queries, categorical, seed: int, did: int, model_factory,
                  exact: bool) -> dict:
    from src import rq1 as R
    ref = R.Condition(R.reference_name(C.RQ1_REFERENCE_SIZE), "size", C.RQ1_REFERENCE_SIZE)
    (X_c, y_c, _), (X_o, y_o, _) = R.draw_contexts(X_pool, y_pool, ref, 2, R.condition_rng(seed, did, ref.name))
    fits = {"C": (X_c, y_c), **variants(X_c, y_c, X_o, y_o, np.random.default_rng([seed, did, 7]))}
    prob, phi, resolved = fit_and_explain(fits, X_queries, categorical, model_factory, exact)
    out = {"context_rows": int(len(y_c)), "exact": exact, "n_queries": int(len(X_queries)),
           "resolved_fingerprint": sorted({str(v) for v in resolved.values()})}
    for quantity, values in (("prob", prob), ("phi", phi)):
        if not values:
            continue
        stats = {}
        for v in VARIANTS:
            d = _per_query(values["C"], values[v])
            stats[v] = {"max": float(d.max()), "median": float(np.median(d))}
            if quantity == "phi":
                stats[v]["queries_with_another_ranking"] = int((_ranking(values[v]) != _ranking(values["C"])).any(axis=1).sum())
        out[quantity] = {"stats": stats, **verdict(stats)}
    out["decided_on"] = "phi" if exact else "prob"
    out["status"] = out[out["decided_on"]]["status"]
    return out


def out_label(seed: int, fingerprint: bool = True, reportable: bool = False) -> str:
    """duplication_check[_nofp] in the probe tree (the first seed, as the earlier rounds wrote it);
    duplication_check_s<seed>[_nofp] in the reportable tree."""
    return "duplication_check" + (f"_s{seed}" if reportable else "") + ("" if fingerprint else "_nofp")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", type=int, nargs="*", help="OpenML ids (default: every locked one)")
    ap.add_argument("--seed", type=int, default=C.RQ1_SEEDS[0])
    ap.add_argument("--n-queries", type=int, default=C.RQ1_N_QUERIES)
    ap.add_argument("--no-fingerprint", action="store_true",
                    help="turn off TabPFN's fingerprint column; writes duplication_check_nofp.json")
    ap.add_argument("--reportable", action="store_true",
                    help=f"write duplication_check_s<seed>.json to {C.RQ1_RESULTS_DIR}/, on the measurement GPU only")
    args = ap.parse_args(argv)
    fingerprint = not args.no_fingerprint
    label = out_label(args.seed, fingerprint, args.reportable)
    out_dir = C.RQ1_RESULTS_DIR if args.reportable else C.RESULTS_DIR
    from scripts.run_rq1 import LOCK, check_measurement_gpu, current_gpu, factories, make_loader
    if args.reportable:
        check_measurement_gpu(current_gpu())
    from tools.run_manifest import write_manifest
    locked = {d["id"]: d for d in json.load(open(LOCK))["datasets"]}
    ids = args.datasets or list(locked)
    write_manifest(out_dir, label,
                   extra={"datasets": ids, "seed": args.seed, "n_queries": args.n_queries, "fingerprint": fingerprint,
                          "invariance_ratio": INVARIANCE_RATIO, "discrimination_ratio": DISCRIMINATION_RATIO})
    load, (model_factory, _) = make_loader(locked), factories("tabpfn", fingerprint)
    result = {"seed": args.seed, "n_queries": args.n_queries, "fingerprint": fingerprint, "invariance_ratio": INVARIANCE_RATIO,
              "discrimination_ratio": DISCRIMINATION_RATIO, "datasets": {}}
    for did in ids:
        sha, X_pool, y_pool, X_test, categorical = load(did, args.seed)
        q_idx = np.random.default_rng(args.seed).choice(len(X_test), size=min(args.n_queries, len(X_test)), replace=False)
        r = check_dataset(X_pool, y_pool, X_test[q_idx], categorical, args.seed, did, model_factory,
                          exact=X_pool.shape[1] <= C.RQ1_EXACT_MAX_D)
        r["table_sha256"] = sha
        result["datasets"][str(did)] = r
        q = r[r["decided_on"]]
        ratios = ", ".join(f"{k} {v:.2e}" for k, v in q.get("ratios", {}).items())
        print(f"{did:>6} {locked[did]['name'][:28]:<28} on {r['decided_on']:<4} {r['status']:<14} {ratios}")
    statuses = [r["status"] for r in result["datasets"].values()]
    result["summary"] = {s: statuses.count(s) for s in ("invariant", "NOT invariant", "UNTESTED")}
    print(f"invariant {result['summary']['invariant']}/{len(statuses)}, NOT invariant "
          f"{result['summary']['NOT invariant']}, UNTESTED {result['summary']['UNTESTED']}")
    path = os.path.join(out_dir, f"{label}.json")
    with open(path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"-> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
