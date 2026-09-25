"""
Order-of-magnitude cost projection for the Phase 1 design (planning aid, NOT a measurement).

Unit times come from a timing_probe output file. By default that is the Phase 0 file
results-probe/timing_probe.json (Colab T4, synthetic n=800 d=30, measured BEFORE the KV
cache was enabled), which gives an upper-bound extrapolation. Pass --timing to project from
a newer probe, for example one measured on the machine that will run the experiments.

    python -m scripts.cost_estimate
    python -m scripts.cost_estimate --timing results-probe/timing_probe_impute.json
"""
from __future__ import annotations
import argparse
import json
import os

import config as C

TIMING = os.path.join("results-probe", "timing_probe.json")

# Levels per operator: default proposal Q2 from the request document (to be confirmed).
LEVELS = {"size": 4, "bootstrap": 1, "subsample80": 1, "class_ratio": 3, "shift": 4}
RQ2_OPERATORS = ("size", "class_ratio", "shift")          # operators applied to C in RQ2
N_WEIGHTED_VARIANTS = 2                                   # V2, V4 carry the permutation-importance cost

CONF = C._PRESETS["confirmatory"]
SEEDS, NQ, M = len(CONF["SEEDS"]), CONF["N_QUERIES"], CONF["M_RESAMPLES"]
K_EXPL, CTRL_NQ = CONF["K_EXPLAINER"], CONF["CTRL_N_QUERIES"]


def rq1_units(n_core, n_domain, aux_on_core_only, m_aux):
    """Number of SHAP explanations (one explanation = one query under one C)."""
    main = ("size", "bootstrap", "subsample80")
    aux = ("class_ratio", "shift")
    n_all = n_core + n_domain
    n_aux = n_core if aux_on_core_only else n_all
    u = sum(LEVELS[o] for o in main) * n_all * SEEDS * NQ * M
    u += sum(LEVELS[o] for o in aux) * n_aux * SEEDS * NQ * m_aux
    # explainer-noise control at the reference C and at the strongest level of each of 4 operators
    ctrl = 5 * n_all * SEEDS * CTRL_NQ * K_EXPL
    return u, ctrl


def rq2_units(n_core, n_domain, aux_on_core_only):
    """Number of weighted W-Araucana explanations (one C per level, as run_pilot_b does now)."""
    n_all = n_core + n_domain
    n_aux = n_core if aux_on_core_only else n_all
    u = LEVELS["size"] * n_all * SEEDS * NQ * N_WEIGHTED_VARIANTS
    u += (LEVELS["class_ratio"] + LEVELS["shift"]) * n_aux * SEEDS * NQ * N_WEIGHTED_VARIANTS
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", default=TIMING, help="timing_probe output file to project from")
    args = ap.parse_args()
    tp = json.load(open(args.timing))
    t_a, t_b = tp["t_a_per_q_resample"], tp["t_b_per_q"]
    source = (f"removal={tp['shap_removal']}, weights={tp.get('tabpfn_model_version')}"
              if "shap_removal" in tp else "Phase 0 file: Colab T4, before KV cache")
    print(f"unit times from {args.timing}: t_a={t_a:.3f} s/explanation, t_b={t_b:.2f} s/query "
          f"(preset={tp['measured_preset']}, {source}, synthetic n={tp['probe_n']} d={tp['probe_d']})")
    print(f"confirmatory preset: seeds={SEEDS} Nq={NQ} M={M} K_explainer={K_EXPL} ctrl_Nq={CTRL_NQ}")
    print(f"levels: {LEVELS}")
    # Phase 0 confirmatory Pilot A as a sanity anchor: 10 datasets x 1 level
    p0 = 10 * SEEDS * NQ * M + 10 * SEEDS * CTRL_NQ * K_EXPL
    print(f"anchor, Phase 0 confirmatory Pilot A: {p0:,} explanations -> {p0 * t_a / 3600:,.0f} h")
    options = [
        ("A full design, 10 core + 10 domain", 10, 10, False, M),
        ("B class_ratio/shift on core only", 10, 10, True, M),
        ("C M=10 for class_ratio/shift", 10, 10, False, 10),
        ("D = B + C", 10, 10, True, 10),
        ("E = D with 5 domain datasets", 10, 5, True, 10),
    ]
    print(f"\n{'option':<38} {'RQ1 expl.':>11} {'RQ1 ctrl':>9} {'RQ1 h':>8} {'RQ2 wtd q.':>11} {'RQ2 h':>8} {'total h':>8} {'days 24/7':>9}")
    for name, nc, nd, core_only, m_aux in options:
        u, ctrl = rq1_units(nc, nd, core_only, m_aux)
        r2 = rq2_units(nc, nd, core_only)
        h1, h2 = (u + ctrl) * t_a / 3600, r2 * t_b / 3600
        print(f"{name:<38} {u:>11,} {ctrl:>9,} {h1:>8,.0f} {r2:>11,} {h2:>8,.0f} {h1 + h2:>8,.0f} {(h1 + h2) / 24:>9,.0f}")
    print("\nNot included (no timing exists yet): recontextualize SHAP subset, faithfulness "
          "perturbation passes, LIME, AraucanaXAI, V1/V3 (no permutation importance), "
          "boundary_shift / transfer-fidelity prediction passes.")


if __name__ == "__main__":
    main()
