"""
SMOKE TEST - runs with numpy/scipy/scikit-learn alone; TabPFN, shapiq and openml are NOT
required. It checks that the pipeline (context resampling -> attribution -> metrics ->
statistics -> gate) and the Pilot B surrogate path both work, before any of the heavy
integrations are involved.

It uses a RandomForest as the black box on synthetic data, so its numbers are NOT results.

    python -m scripts.smoke_test
"""
from __future__ import annotations
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

import config as C
from src.models import SklearnContextModel
from src.explainers import SamplingShapleyExplainer
from src import pilot_core as PC
from src import stats as S
from src import gate as G


def synth(seed, n=600, d=10, informative=4):
    X, y = make_classification(n_samples=n, n_features=d, n_informative=informative,
                               n_redundant=2, random_state=seed, class_sep=1.2)
    return X.astype(float), y.astype(int)


def pilot_a_smoke(n_datasets=2, m_resamples=5, n_queries=8):
    model = SklearnContextModel()
    per_dataset = []
    for k in range(n_datasets):
        X, y = synth(seed=100 + k)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
        queries = PC.pick_queries(Xte, yte, n_queries, seed=0)

        def run_context(X_C, y_C, x, _m=model):
            pf = _m.bind(X_C, y_C)
            expl = SamplingShapleyExplainer(n_perm=10, seed=0)
            return expl.attribute(pf, X_C, x), float(pf(np.atleast_2d(x))[0])

        def attribute_seeded(est, X_C, y_C, x, j):
            pf = lambda X: est.predict_proba(np.atleast_2d(X))[:, 1]
            return SamplingShapleyExplainer(n_perm=10, seed=j + 1).attribute(pf, X_C, x)

        agg = PC.stability_dataset(run_context, Xtr, ytr, queries, frac=1.0,
                                   m_resamples=m_resamples, seed=0)
        noise = PC.explainer_noise_dataset(model, attribute_seeded, Xtr, ytr,
                                           queries[: min(len(queries), 5)], k_explainer=4)
        agg.update(noise)
        agg["dataset_id"] = k
        per_dataset.append(agg)
        print(f"  [A] ds{k}: instab={agg['instability']:.3f} "
              f"pred_instab={agg['pred_instability']:.3f} "
              f"expl_noise={agg['explainer_instability']:.3f} top5J={agg['top5_jaccard']:.3f}")
    return per_dataset


def pilot_b_smoke(n_datasets=2, n_queries=6):
    """Exercise the original W-Araucana code through a RandomForest: V2 weighted vs V1 plain."""
    model = SklearnContextModel()
    per_dataset = []
    for k in range(n_datasets):
        X, y = synth(seed=200 + k)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
        queries = PC.pick_queries(Xte, yte, n_queries, seed=0)
        feat = [f"f{i}" for i in range(X.shape[1])]
        v2 = PC.waraucana_orig_dataset(model, Xtr, ytr, queries, feat,
                                       use_weighting=True, use_smote=False, seed=0)
        v1 = PC.waraucana_orig_dataset(model, Xtr, ytr, queries, feat,
                                       use_weighting=False, use_smote=False, seed=0)
        per_dataset.append({"dataset_id": k, "fidelity": v2["fidelity"]})
        print(f"  [B] ds{k}: W-Araucana V2 (weighted) fid={v2['fidelity']:.3f} "
              f"(depth={v2['tree_depth']}, rule_len={v2['rule_length']}) | "
              f"V1 (unweighted) fid={v1['fidelity']:.3f}")
    return per_dataset


def main():
    print("== Pilot A: explanation stability ==")
    a = pilot_a_smoke()
    print("== Pilot B: surrogate fidelity ==")
    b = pilot_b_smoke()

    print("== Gate (real thresholds from config; the smoke test only checks the code path) ==")
    ga = G.eval_g0_a(a); gb = G.eval_g0_b(b)
    print(f"  G0-A: {'PASS' if ga['pass'] else 'FAIL'} ({ga['n_pass']}/{ga['n_total']})")
    print(f"  G0-B: {'PASS' if gb['pass'] else 'FAIL'} ({gb['n_pass']}/{gb['n_total']})")
    print("  bootstrap CI (instability across datasets):",
          S.bootstrap_ci([r["instability"] for r in a]))
    print("\nSMOKE OK - the pipeline runs. Install tabpfn, shapiq and openml for the real pilot.")


if __name__ == "__main__":
    main()
