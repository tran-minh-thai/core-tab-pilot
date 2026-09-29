"""
Feasibility check before committing to a larger GPU run. This is a separate go/no-go
decision from the G0 gate and combines two axes:

  (1) COMPUTE AND COST - project the timings measured under the 'probe' preset onto the
      'confirmatory' configuration, scaling by the parameter ratios and the expected GPU
      speed-up, to give hours and cost.
  (2) SIGNAL - summarise what the probe run showed, read from its g0_report.json.

Proceed only when BOTH axes are satisfactory.

    python -m scripts.feasibility_pro --gpu-speedup 3 --usd-per-hour 1.2 --budget-usd 150

--gpu-speedup is relative to the machine the probe ran on; adjust it to the actual pair of
GPUs rather than trusting the default.
"""
from __future__ import annotations
import argparse, json, os
import config as C


def project_compute(tp, gpu_speedup):
    """
    tp is the parsed timing_probe.json. Projects onto the 'confirmatory' preset.

    Measured caveat: this workload is OVERHEAD-BOUND and does NOT scale linearly with the
    parameters.
      - Pilot A is roughly budget-independent (2.475 s @512 vs 2.627 s @2048), so it is not
        scaled by the budget at all.
      - Pilot B scales SUB-linearly with perm_repeats x neighbourhood, so the parameter
        ratio used here is an UPPER BOUND and will read slower than reality.
    The accurate route is to run timing_probe under PRESET='confirmatory' and leave the
    scaling at 1, applying only the GPU speed-up.
    """
    conf = C._PRESETS["confirmatory"]
    same = (tp.get("measured_preset") == "confirmatory")
    a_scale = 1.0                                                        # budget-independent
    b_scale = 1.0 if same else (conf["N_PERM_REPEATS"] / tp["perm_repeats"]) * \
              (conf["N_NEIGHBORHOOD"] / tp["n_neighborhood"])           # upper bound
    t_a = tp["t_a_per_q_resample"] * a_scale / gpu_speedup
    t_b = tp["t_b_per_q"] * b_scale / gpu_speedup

    units_a = C.N_DATASETS_PILOT_A * conf["N_QUERIES"] * conf["M_RESAMPLES"] * len(conf["SEEDS"])
    units_ctrl = C.N_DATASETS_PILOT_A * C.CTRL_N_QUERIES * conf["K_EXPLAINER"] * len(conf["SEEDS"])
    units_b = C.N_DATASETS_PILOT_B * conf["N_QUERIES"] * len(conf["SEEDS"])
    sec_a = t_a * (units_a + units_ctrl)                                 # resampling + control
    sec_b = t_b * units_b * 1.1                                          # +10% for the V1 variant
    return {"hours_a": sec_a / 3600, "hours_b": sec_b / 3600,
            "hours_total": (sec_a + sec_b) / 3600,
            "hours_per_seed": (sec_a + sec_b) / 3600 / len(conf["SEEDS"]),
            "n_seeds": len(conf["SEEDS"])}


def summarize_signal(g0):
    """Summarise the probe run's signal. These are exploratory numbers, not results."""
    a = g0.get("pilot_a", []); b = g0.get("pilot_b", [])
    rq1_decouple = sum(1 for r in a
                       if (r["instability"] - r["pred_instability"]) >= C.G0_A_MIN_MARGIN_OVER_PRED)
    rq1_absthr = sum(1 for r in a if r["instability"] >= C.G0_A_MIN_INSTABILITY)
    fid = [r["fidelity"] for r in b if r.get("fidelity") == r.get("fidelity")]
    return {"n_a": len(a), "rq1_decouple": rq1_decouple, "rq1_absthr": rq1_absthr,
            "rq2_fid_median": (sorted(fid)[len(fid)//2] if fid else float("nan")),
            "n_b": len(b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu-speedup", type=float, default=3.0,
                    help="how many times faster the target GPU is than the probe machine")
    ap.add_argument("--usd-per-hour", type=float, default=0.0,
                    help="GPU price per hour (0 for a flat subscription)")
    ap.add_argument("--budget-usd", type=float, default=None, help="maximum budget in USD")
    ap.add_argument("--session-hours", type=float, default=24.0, help="max hours per session")
    ap.add_argument("--timing", default=None, help="timing_probe output file (default: n=800, d=30)")
    args = ap.parse_args()

    # One timing file per Shapley removal paradigm; the configured paradigm is the one projected.
    from scripts.timing_probe import probe_tag
    tp_fp = args.timing or os.path.join(C.RESULTS_DIR, "timing_probe_" + probe_tag(
        C.SHAP_REMOVAL, C.TABPFN_INFERENCE_PRECISION, 800, 30) + ".json")
    g0_fp = os.path.join(C.RESULTS_DIR, "g0_report.json")
    if not os.path.exists(tp_fp):
        print(f"[x] Missing {tp_fp} - run 'python -m scripts.timing_probe' under "
              f"PRESET='probe' first.")
        return
    tp = json.load(open(tp_fp))
    if tp.get("measured_preset") != "probe":
        print(f"[!] timing_probe was measured under PRESET='{tp.get('measured_preset')}', "
              f"not 'probe'. The projection still runs, but check it.")

    comp = project_compute(tp, args.gpu_speedup)
    print("===== AXIS 1: COMPUTE AND COST (confirmatory configuration) =====")
    print(f"  Assuming the target GPU is {args.gpu_speedup}x faster. Confirmatory settings: "
          f"Nq={C._PRESETS['confirmatory']['N_QUERIES']}, M={C._PRESETS['confirmatory']['M_RESAMPLES']}, "
          f"{comp['n_seeds']} seeds, budget={C._PRESETS['confirmatory']['SHAP_MAX_BUDGET']}.")
    print(f"  Pilot A ~ {comp['hours_a']:.1f} h | Pilot B ~ {comp['hours_b']:.1f} h | "
          f"TOTAL ~ {comp['hours_total']:.1f} h ({comp['hours_per_seed']:.1f} h per seed)")
    if args.usd_per_hour:
        cost = comp["hours_total"] * args.usd_per_hour
        print(f"  Cost ~ ${cost:.0f} (at ${args.usd_per_hour}/h)"
              + (f"  -> {'WITHIN' if args.budget_usd and cost<=args.budget_usd else 'OVER'} "
                 f"the ${args.budget_usd:.0f} budget" if args.budget_usd else ""))
    fits = comp["hours_per_seed"] <= args.session_hours
    print(f"  Each seed {'FITS' if fits else 'EXCEEDS'} a {args.session_hours:.0f} h session "
          f"({'run seed by seed' if fits else 'needs background execution or smaller chunks'}).")

    print("\n===== AXIS 2: SIGNAL FROM THE PROBE RUN =====")
    if os.path.exists(g0_fp):
        s = summarize_signal(json.load(open(g0_fp)))
        print(f"  Stability: {s['rq1_decouple']}/{s['n_a']} datasets separate explanation from "
              f"prediction instability by >= {C.G0_A_MIN_MARGIN_OVER_PRED}; "
              f"{s['rq1_absthr']}/{s['n_a']} exceed the diagnostic level "
              f"{C.G0_A_MIN_INSTABILITY}.")
        print(f"  Fidelity: median = {s['rq2_fid_median']:.2f} over {s['n_b']} dataset(s).")
        print("  (Exploratory numbers from a reduced configuration: direction only.)")
    else:
        print(f"  No {g0_fp} yet - run the probe pilot and evaluate_gate to get a signal.")

    print("\n===== DECISION =====")
    print("  Proceed only when BOTH hold: (1) the total hours and cost fit the budget and each "
          "seed fits one session; AND")
    print("  (2) the separation is consistent across most datasets and fidelity is measurable.")
    print("  If compute is the blocker, reduce Nq or M, or use a faster GPU. If the signal is "
          "weak, revisit the hypothesis rather than spending the budget.")


if __name__ == "__main__":
    main()
