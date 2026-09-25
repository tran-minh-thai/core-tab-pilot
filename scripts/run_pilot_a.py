"""
Pilot A - stability of TabPFN explanations under resampling of the context set.

Runs over the locked dataset list using the main explainer (shapiq). Writes one JSON file
per seed into the results directory that the current PRESET selects.

    python -m scripts.run_pilot_a --locked results-invariant/locked_datasets.json
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

import config as C
from src import data as D
from src.models import TabPFNContextModel
from src.explainers import ShapiqTabPFNExplainer, SamplingShapleyExplainer
from src import pilot_core as PC
from tools.run_manifest import write_manifest


def build_run_context(model, explainer, use_shapiq):
    """Bundle (attribution, prediction) under one context C. Both the shapiq explainer and
    W-Araucana need a fitted estimator rather than a bare predict function."""
    def run_context(X_C, y_C, x):
        est = model.fit_estimator(X_C, y_C)               # f(.;C) held fixed
        # The prediction is read BEFORE the explainer runs: a removal paradigm that re-fits
        # the model (recontextualize) must not be able to change the model being measured.
        prob = float(est.predict_proba(np.atleast_2d(x))[0, 1])
        if use_shapiq:
            phi = explainer.attribute(est, X_C, y_C, x)   # shapiq get_tabpfn_*_explainer
        else:
            pf = lambda X: est.predict_proba(np.atleast_2d(X))[:, 1]
            phi = explainer.attribute(pf, X_C, x)         # SamplingShapley (control)
        return phi, prob
    return run_context


def make_attribute_seeded(explainer_name, seed):
    """Return attribute_seeded(est, X_C, y_C, x, j), which runs the explainer with a
    DIFFERENT seed at a fixed context C."""
    def attribute_seeded(est, X_C, y_C, x, j):
        if explainer_name == "shapiq":
            expl = ShapiqTabPFNExplainer(method=C.SHAP_REMOVAL, max_budget=C.SHAP_MAX_BUDGET,
                                         random_state=1000 * seed + j)
            return expl.attribute(est, X_C, y_C, x)
        expl = SamplingShapleyExplainer(n_perm=50, seed=1000 * seed + j)
        pf = lambda X: est.predict_proba(np.atleast_2d(X))[:, 1]
        return expl.attribute(pf, X_C, x)
    return attribute_seeded


def run_one_seed(dataset_ids, seed, explainer_name="shapiq", n_queries=None):
    n_queries = n_queries or C.N_QUERIES
    model = TabPFNContextModel(passthrough_inf=(C.SHAP_REMOVAL == "inf"))
    if explainer_name == "shapiq":
        explainer = ShapiqTabPFNExplainer(method=C.SHAP_REMOVAL, max_budget=C.SHAP_MAX_BUDGET,
                                          random_state=seed)  # main explainer
        use_shapiq = True
    else:
        explainer = SamplingShapleyExplainer(n_perm=50, seed=seed)             # control
        use_shapiq = False
    run_context = build_run_context(model, explainer, use_shapiq)
    attribute_seeded = make_attribute_seeded(explainer_name, seed)

    per_dataset = []
    for did in dataset_ids:
        X, y = D.load_dataset(did)
        Xtr, Xte, ytr, yte = D.split_and_scale(X, y, test_size=0.3, seed=seed,
                                               standardize=C.STANDARDIZE)
        queries = PC.pick_queries(Xte, yte, n_queries, seed, mode=C.QUERY_MODE,
                                  model=model, X_pool=Xtr, y_pool=ytr)
        # (1) instability under context RESAMPLING, reported at |C| = 100% for the gate
        agg = PC.stability_dataset(run_context, Xtr, ytr, queries,
                                   frac=1.0, m_resamples=C.M_RESAMPLES, seed=seed)
        # (1b) optional |C| sweep: does instability rise as the context shrinks?
        if C.SWEEP_CONTEXT_A:
            agg["instability_by_frac"] = {
                f"{fr:.2f}": PC.stability_dataset(run_context, Xtr, ytr, queries,
                                                  frac=fr, m_resamples=C.M_RESAMPLES, seed=seed)["instability"]
                for fr in C.CONTEXT_FRACTIONS}
        # (2) CONTROL: explainer noise at a FIXED C, on a query subset to keep it cheap
        ctrl_q = queries[: min(len(queries), C.CTRL_N_QUERIES)]
        noise = PC.explainer_noise_dataset(model, attribute_seeded, Xtr, ytr, ctrl_q, C.K_EXPLAINER)
        agg.update(noise)                                  # explainer_instability, explainer_top5_jaccard
        agg["dataset_id"] = int(did)
        per_dataset.append(agg)
    return per_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--locked", required=True, help="JSON file holding the locked dataset list")
    ap.add_argument("--out", default=None,
                    help="output directory (default: chosen by PRESET)")
    ap.add_argument("--explainer", default="shapiq", choices=["shapiq", "sampling"])
    # --- overrides for a reduced validation run; the defaults are the frozen configuration ---
    ap.add_argument("--n-queries", type=int, default=None, help="OVERRIDE Nq (validation only)")
    ap.add_argument("--seeds", default=None, help="OVERRIDE seeds, e.g. '11' or '11,22'")
    ap.add_argument("--max-datasets", type=int, default=None, help="OVERRIDE dataset count")
    args = ap.parse_args()
    out_dir = args.out or C.RESULTS_DIR
    os.makedirs(out_dir, exist_ok=True)

    n_ds = args.max_datasets or C.N_DATASETS_PILOT_A
    dataset_ids = D.load_locked(args.locked)[:n_ds]
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else C.SEEDS
    if args.n_queries or args.max_datasets:   # --seeds alone is just running seed by seed
        print("[!] VALIDATION run: scope reduced below the configuration. Not a reportable run.")

    # Provenance first, so a run that crashes halfway still leaves a record of what it was.
    write_manifest(out_dir, f"pilot_a_{'-'.join(map(str, seeds))}", data_files=[args.locked],
                   extra={"explainer": args.explainer, "dataset_ids": dataset_ids,
                          "n_queries_override": args.n_queries,
                          "model": TabPFNContextModel(
                              passthrough_inf=(C.SHAP_REMOVAL == "inf")).describe()})

    for seed in seeds:
        res = run_one_seed(dataset_ids, seed, explainer_name=args.explainer, n_queries=args.n_queries)
        with open(os.path.join(out_dir, f"pilot_a_{seed}.json"), "w") as f:
            json.dump(res, f, indent=2)
        print(f"[seed {seed}] finished {len(res)} dataset(s) -> {out_dir}")
    print("Pilot A done. Next: python -m scripts.evaluate_gate")


if __name__ == "__main__":
    main()
