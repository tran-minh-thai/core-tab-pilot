"""
Order-of-magnitude cost projection for the Phase 1 design options (planning aid, NOT a
measurement).

Counts (explanations, model fits, weighted surrogate queries) follow from the design alone
and do not depend on the machine. Hours = counts x unit times, and the unit times come from
a timing_probe output file. By default that is the Phase 0 file
results-probe/timing_probe.json (Colab T4, synthetic n=800 d=30, measured BEFORE the KV
cache was enabled, and without a separate fit time). Pass --timing to project from a newer
probe, for example one measured on the machine that will run the experiments.

    python -m scripts.cost_estimate
    python -m scripts.cost_estimate --timing results-probe/timing_probe_impute_float32_n500_d9.json

Two ways of organising RQ1 are counted:
  per (query, C)  one TabPFN fit for every explanation, as run_pilot_a does now;
  per C           each context set is fitted once and every query is explained on it. This
                  is possible because the M context sets of a (dataset, seed, level) are the
                  same for every query, and gives the same explanations with fewer fits.
"""
from __future__ import annotations
import argparse
import json
import os

import config as C

TIMING = os.path.join("results-probe", "timing_probe.json")
MAIN_OPS = ("size", "bootstrap", "subsample80")      # run on every dataset
AUX_OPS = ("class_ratio", "shift")                   # optionally on the core datasets only

CONF = C._PRESETS["confirmatory"]
_FULL = dict(n_core=10, n_domain=10, aux_core_only=False, seeds=len(CONF["SEEDS"]),
             nq=CONF["N_QUERIES"], m=CONF["M_RESAMPLES"], m_aux=CONF["M_RESAMPLES"],
             levels={"size": 4, "bootstrap": 1, "subsample80": 1, "class_ratio": 3, "shift": 4},
             ctrl_settings=5, ctrl_nq=CONF["CTRL_N_QUERIES"], k=CONF["K_EXPLAINER"],
             rq2_size=4, rq2_aux=3 + 4, rq2_nq=CONF["N_QUERIES"], rq2_weighted=2)


def _design(**changes):
    d = dict(_FULL)
    d.update(changes)
    return d


DESIGNS = [
    ("A full design, 10 core + 10 domain", _design()),
    ("B class_ratio/shift on core only", _design(aux_core_only=True)),
    ("C M=10 for class_ratio/shift", _design(m_aux=10)),
    ("D = B + C", _design(aux_core_only=True, m_aux=10)),
    ("E = D with 5 domain datasets", _design(n_domain=5, aux_core_only=True, m_aux=10)),
    # Compact: keep the number of datasets (the unit of analysis in the statistical tests),
    # cut the within-dataset repetitions and the number of levels. One M for every operator
    # and K = M for the explainer control: without ties 1 - W = (M-1)/M * (1 - mean pairwise
    # Spearman), so instabilities computed from different numbers of rankings are not comparable.
    ("F compact: 15 ds, 3 seeds, Nq30, M10", _design(
        n_domain=5, seeds=3, nq=30, m=10, m_aux=10,
        levels={"size": 3, "bootstrap": 1, "subsample80": 0, "class_ratio": 2, "shift": 2},
        ctrl_settings=5, ctrl_nq=10, k=10, rq2_size=3, rq2_aux=2 + 2, rq2_nq=30, rq2_weighted=2)),
    # Minimal: two points per operator (reference and strongest), one weighted variant.
    ("G minimal: 15 ds, 3 seeds, Nq20, M10", _design(
        n_domain=5, aux_core_only=True, seeds=3, nq=20, m=10, m_aux=10,
        levels={"size": 2, "bootstrap": 1, "subsample80": 0, "class_ratio": 1, "shift": 1},
        ctrl_settings=3, ctrl_nq=10, k=10, rq2_size=2, rq2_aux=1 + 1, rq2_nq=20, rq2_weighted=1)),
]


def counts(d):
    """Design -> machine-independent counts."""
    n_all = d["n_core"] + d["n_domain"]
    n_aux = d["n_core"] if d["aux_core_only"] else n_all
    lv = d["levels"]
    main_c = sum(lv[o] for o in MAIN_OPS) * n_all * d["seeds"] * d["m"]      # context sets
    aux_c = sum(lv[o] for o in AUX_OPS) * n_aux * d["seeds"] * d["m_aux"]
    contexts = main_c + aux_c
    expl = contexts * d["nq"]
    ctrl = d["ctrl_settings"] * n_all * d["seeds"] * d["ctrl_nq"] * d["k"]
    ctrl_fits = d["ctrl_settings"] * n_all * d["seeds"]
    # RQ2 applies size on every dataset; class_ratio and shift follow aux_core_only as in RQ1
    rq2 = (d["rq2_size"] * n_all + d["rq2_aux"] * n_aux) * d["seeds"] * d["rq2_nq"] * d["rq2_weighted"]
    return {"expl": expl, "ctrl": ctrl, "fits_per_query": expl + ctrl_fits,
            "fits_per_context": contexts + ctrl_fits, "rq2": rq2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", default=TIMING, help="timing_probe output file to project from")
    ap.add_argument("--hours-per-day", type=float, default=24.0,
                    help="hours per day the machine can run experiments (days column)")
    args = ap.parse_args()
    tp = json.load(open(args.timing))
    t_a, t_b = tp["t_a_per_q_resample"], tp["t_b_per_q"]
    t_fit = tp.get("t_fit")
    source = (f"removal={tp['shap_removal']}, weights={tp.get('tabpfn_model_version')}"
              if "shap_removal" in tp else "Phase 0 file: Colab T4, before KV cache")
    print(f"unit times from {args.timing}: t_a={t_a:.3f} s/explanation, t_b={t_b:.2f} s/query, "
          f"t_fit={'not measured' if t_fit is None else f'{t_fit:.3f} s'} "
          f"(preset={tp['measured_preset']}, {source}, synthetic n={tp['probe_n']} d={tp['probe_d']})")
    if t_fit is None:
        print("[!] this file has no fit time: RQ1 hours below EXCLUDE all TabPFN fits and are a "
              "LOWER bound for the current per-(query, C) code")
    print(f"\n{'option':<38} {'RQ1 expl.':>10} {'ctrl':>8} {'fits/(q,C)':>11} {'fits/C':>8} "
          f"{'RQ2 q.':>8} {'RQ1 h':>7} {'RQ2 h':>7} {'total h':>8} {f'days@{args.hours_per_day:g}h':>9}")
    for name, d in DESIGNS:
        c = counts(d)
        h1 = (c["expl"] + c["ctrl"]) * t_a / 3600
        if t_fit is not None:
            h1 += c["fits_per_context"] * t_fit / 3600       # the per-C organisation
        h2 = c["rq2"] * t_b / 3600
        print(f"{name:<38} {c['expl']:>10,} {c['ctrl']:>8,} {c['fits_per_query']:>11,} "
              f"{c['fits_per_context']:>8,} {c['rq2']:>8,} {h1:>7,.0f} {h2:>7,.0f} "
              f"{h1 + h2:>8,.0f} {(h1 + h2) / args.hours_per_day:>9,.1f}")
    if t_fit is not None:
        print("\nRQ1 h assumes the per-C organisation (fits/C). With the current per-(query, C) "
              "code add (fits/(q,C) - fits/C) x t_fit.")
    print("\nNot included (no timing exists yet): recontextualize SHAP subset, faithfulness "
          "perturbation passes, LIME, AraucanaXAI, V1/V3 (no permutation importance), "
          "boundary_shift / transfer-fidelity prediction passes.")


if __name__ == "__main__":
    main()
