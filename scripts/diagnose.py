"""
Two diagnostics run against the pilot output before committing to a larger run:
  (A) is the prediction-instability control trivial, i.e. are the queries all so confident
      that the prediction could not have moved anyway?
  (B) does surrogate fidelity DEGRADE as |C| shrinks, and does weighting show any advantage
      at the smaller context sizes?

    python -m scripts.diagnose
"""
from __future__ import annotations
import glob, json, os
import numpy as np

import config as C


def _load(pattern):
    out = {}
    for fp in sorted(glob.glob(pattern)):
        seed = os.path.splitext(fp)[0].split("_")[-1]
        out[seed] = json.load(open(fp))
    return out


def diag_pred(runs):
    print("===== (A) prediction-instability diagnostic =====")
    if not runs:
        print("  no pilot_a results found"); return
    res = next(iter(runs.values()))
    print(f"  {'ds':>6} {'instab':>7} {'q_conf':>7} {'pp_std':>7} {'flip':>6}  flag")
    confs = []
    for r in res:
        conf = r.get("query_confidence", float("nan")); confs.append(conf)
        flag = "HIGH-CONFIDENCE" if conf >= 0.9 else ("near-boundary" if conf <= 0.5 else "")
        print(f"  {r['dataset_id']:>6} {r['instability']:>7.3f} {conf:>7.3f} "
              f"{r.get('pred_prob_std',float('nan')):>7.3f} {r.get('pred_instability',float('nan')):>6.3f}  {flag}")
    if np.all(np.isnan(confs)):
        print("  [!] No 'query_confidence' field - these result files predate that metric. "
              "Re-run run_pilot_a.")
        return
    med = float(np.nanmedian(confs))
    print(f"  -> median query_confidence = {med:.3f}  (over {len(confs)} dataset(s))")
    if med >= 0.9:
        print("  [!] The queries are mostly high-confidence, so a prediction instability near "
              "zero is partly trivial.")
        print("      Set QUERY_MODE='boundary' in config and re-run Pilot A to stress-test it.")
    else:
        print("  OK: the queries span a range of confidences, so the separation is not an "
              "artefact of easy queries.")


def diag_rq2(runs):
    print("\n===== (B) surrogate fidelity across |C| (V2 weighted vs V1 unweighted) =====")
    if not runs:
        print("  no pilot_b results found"); return
    res = next(iter(runs.values()))
    if "by_frac" not in res[0]:
        print("  [!] These pilot_b results have no |C| sweep - re-run run_pilot_b."); return
    for r in res:
        print(f"  ds{r['dataset_id']}:")
        fracs = sorted(r["by_frac"].keys())
        v2s, v1s = [], []
        for fr in fracs:
            v2 = r["by_frac"][fr]["V2_weighted"]; v1 = r["by_frac"][fr]["V1_unweighted"]
            f2 = v2["fidelity"] if v2 else float("nan"); f1 = v1["fidelity"] if v1 else float("nan")
            v2s.append(f2); v1s.append(f1)
            d2 = v2["tree_depth"] if v2 else float("nan"); d1 = v1["tree_depth"] if v1 else float("nan")
            print(f"     |C|={fr}: fidelity V2={f2:.3f} (depth {d2:.1f}) | V1={f1:.3f} (depth {d1:.1f})")
        degrade = (max(v2s) - min(v2s)) if v2s else 0
        gain = float(np.nanmean(np.array(v2s) - np.array(v1s)))
        print(f"     -> V2 fidelity varies by {degrade:.3f} across |C|; mean V2-V1 margin {gain:+.3f}")
    print("  Reading it: if fidelity does not move and V2 is level with V1 at every |C|, this "
          "comparison has no signal and needs harder datasets or a smaller |C|.")
    print("  If fidelity drops at small |C| and V2 exceeds V1, the effect is measurable.")


def main(results_dir=None):
    results_dir = results_dir or C.RESULTS_DIR
    print(f"(reading {results_dir})")
    diag_pred(_load(os.path.join(results_dir, "pilot_a_*.json")))
    diag_rq2(_load(os.path.join(results_dir, "pilot_b_*.json")))


if __name__ == "__main__":
    main()
