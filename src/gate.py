"""
G0 feasibility gate. Thresholds come from config, where they are frozen.
Each sub-gate returns a pass/fail verdict together with the action to take on a failure.
"""
from __future__ import annotations
import numpy as np
import config as C


def eval_g0_a(per_dataset):
    """
    G0-A is framed around DECOUPLING; the earlier absolute 0.30 threshold was dropped.
    A dataset PASSES when all three hold:
      (i)   decoupled from PREDICTION:  instability - pred_instability      >= G0_A_MIN_MARGIN_OVER_PRED
      (ii)  above EXPLAINER NOISE:      instability - explainer_instability >= G0_A_MARGIN_OVER_EXPL
      (iii) the feature set moves:      top5_jaccard <= G0_A_MAX_TOP5_JACCARD
    per_dataset needs the keys: instability, pred_instability, explainer_instability,
    top5_jaccard. The gate passes when at least G0_A_MIN_DATASETS datasets satisfy all
    three. Conditions (i) and (ii) together are what makes the signal a real context
    effect rather than prediction instability or Shapley sampling noise.
    """
    passed, detail = [], []
    for r in per_dataset:
        d_pred = (r["instability"] - r["pred_instability"]) >= C.G0_A_MIN_MARGIN_OVER_PRED
        d_expl = (r["instability"] - r.get("explainer_instability", float("nan"))) >= C.G0_A_MARGIN_OVER_EXPL
        feats = r["top5_jaccard"] <= C.G0_A_MAX_TOP5_JACCARD
        ok = bool(d_pred and d_expl and feats)
        passed.append(ok)
        detail.append({"dataset_id": r.get("dataset_id"), "pass": ok,
                       "decouple_pred": bool(d_pred), "over_explainer": bool(d_expl),
                       "feats_shift": bool(feats),
                       "instability": r["instability"],
                       "explainer_instability": r.get("explainer_instability"),
                       "pred_instability": r["pred_instability"]})
    n_pass = int(np.sum(passed))
    verdict = n_pass >= C.G0_A_MIN_DATASETS
    return {"gate": "G0-A", "pass": verdict, "n_pass": n_pass,
            "n_total": len(per_dataset), "per_dataset_pass": passed, "detail": detail,
            "criteria": {"margin_over_pred": C.G0_A_MIN_MARGIN_OVER_PRED,
                         "margin_over_explainer": C.G0_A_MARGIN_OVER_EXPL,
                         "max_top5_jaccard": C.G0_A_MAX_TOP5_JACCARD,
                         "min_datasets": C.G0_A_MIN_DATASETS},
            "action_if_fail": "Many failures on (ii) mean the explainer noise is large: raise the "
                              "budget, average more runs, or use a deterministic explainer. A "
                              "failure on (i) means the context effect itself is weak."}


def eval_g0_b(per_dataset):
    """per_dataset: dicts carrying 'fidelity' (median local fidelity). Passes when at least
    G0_B_MIN_DATASETS datasets reach the threshold."""
    passed = [bool(r["fidelity"] >= C.G0_B_MIN_FIDELITY) for r in per_dataset]
    n_pass = int(np.sum(passed))
    verdict = n_pass >= C.G0_B_MIN_DATASETS
    return {"gate": "G0-B", "pass": verdict, "n_pass": n_pass,
            "n_total": len(per_dataset), "per_dataset_pass": passed,
            "action_if_fail": "Adjust the neighbourhood size and max_depth; if it still fails, "
                              "revisit the local-surrogate assumption."}


def eval_g0_repro(reported_acc, reproduced_acc):
    ok = abs(reproduced_acc - reported_acc) <= C.G0_REPRO_TOL
    return {"gate": "G0-repro", "pass": bool(ok),
            "reported": reported_acc, "reproduced": reproduced_acc, "tol": C.G0_REPRO_TOL,
            "action_if_fail": "Check versions and configuration; the pilot does not count "
                              "until this passes."}


def overall(*gates):
    verdict = all(g["pass"] for g in gates)
    return {"gate": "G0", "pass": bool(verdict),
            "decision": "PROCEED" if verdict else "STOP - fix the failing gate and re-run",
            "subgates": list(gates)}
