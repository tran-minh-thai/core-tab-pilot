"""The cost projection's counts must equal a direct enumeration of each design."""
from __future__ import annotations
import json
import subprocess
import sys

from scripts.cost_estimate import DESIGNS, counts


def _enumerate(d):
    n_all = d["n_core"] + d["n_domain"]
    expl = ctrl = rq2 = contexts = 0
    for ds in range(n_all):
        core = ds < d["n_core"]
        for _seed in range(d["seeds"]):
            for op, n_levels in d["levels"].items():
                aux = op in ("class_ratio", "shift")
                if aux and d["aux_core_only"] and not core:
                    continue
                for _level in range(n_levels):
                    for _c in range(d["m_aux"] if aux else d["m"]):
                        contexts += 1
                        expl += d["nq"]
            ctrl += d["ctrl_settings"] * d["ctrl_nq"] * d["k"]
            n_rq2 = d["rq2_size"] + (d["rq2_aux"] if (core or not d["aux_core_only"]) else 0)
            rq2 += n_rq2 * d["rq2_nq"] * d["rq2_weighted"]
    ctrl_fits = d["ctrl_settings"] * n_all * d["seeds"]
    return {"expl": expl, "ctrl": ctrl, "rq2": rq2, "fits_per_context": contexts + ctrl_fits,
            "fits_per_query": expl + ctrl_fits}


def test_counts_match_enumeration_for_every_design():
    assert len(DESIGNS) >= 7
    for name, d in DESIGNS:
        assert counts(d) == _enumerate(d), name


def test_fit_time_enters_rq1_hours(tmp_path):
    base = {"t_a_per_q_resample": 1.0, "t_b_per_q": 1.0, "measured_preset": "probe",
            "shap_removal": "impute", "tabpfn_model_version": "v3.5", "probe_n": 800, "probe_d": 30}
    out = {}
    for label, extra in (("no_fit", {}), ("fit", {"t_fit": 3600.0})):
        fp = tmp_path / f"{label}.json"
        fp.write_text(json.dumps({**base, **extra}))
        out[label] = subprocess.run([sys.executable, "-m", "scripts.cost_estimate", "--timing", str(fp)],
                                    capture_output=True, text=True, check=True).stdout
    assert "LOWER bound" in out["no_fit"] and "LOWER bound" not in out["fit"]
    g = counts(dict(DESIGNS)["G minimal: 15 ds, 3 seeds, Nq20, M10"])
    # with t_fit = 1 h, RQ1 hours grow by exactly fits_per_context
    row = lambda text: next(l for l in text.splitlines() if l.startswith("G minimal"))
    rq1 = lambda line: float(line.split()[-4].replace(",", ""))
    assert round(rq1(row(out["fit"])) - rq1(row(out["no_fit"]))) == g["fits_per_context"]


def test_days_column_uses_hours_per_day():
    run = lambda *a: subprocess.run([sys.executable, "-m", "scripts.cost_estimate", *a],
                                    capture_output=True, text=True, check=True).stdout
    row = lambda text: next(l for l in text.splitlines() if l.startswith("F compact")).split()
    full, day8 = row(run()), row(run("--hours-per-day", "8"))
    assert full[-2] == day8[-2]                                   # same total hours
    assert abs(float(day8[-1].replace(",", "")) - 3 * float(full[-1].replace(",", ""))) < 0.2
