"""
Every number the thesis report takes from the measurement campaign, read from the artifacts and
written as one data file with the source of each value. The report never types a number: a tool
on the report side turns this file into LaTeX definitions.

Sources (all produced on the measurement machine, or computed from its results):
  MEASUREMENT_MACHINE.json                                     machine
  results/*/run_meta_*.json                                    library versions, code hash, commit
  results/duplication_check_s11.json                           context-variant check (seed 11)
  results-invariant/rq1_analysis/r1_exact/                      RQ1 summary, hypotheses, pairs: the
                                                               campaign with 29, 31 and 46938 explained exactly
  results-invariant/rq1_analysis/results_rq1_M10_nq30/          the campaign's own analysis (H5, E: approximate runs)
  results-invariant/{baseline_switch,figure2,oddshap_error}/    baseline switches, curvature by seed, old vs exact values
  results-invariant/rq2_analysis/results_rq2_nq30/              RQ2 summary, hypotheses, transfer
  results-invariant/margin_certificate/r1_exact/                sign and finite-sample certificates

    python -m scripts.report_numbers

Writes results-invariant/report_numbers/numbers.json: {"values": {key: {"value", "source"}},
"provenance": {...}}. Exits non-zero when a source is missing, the campaign mixes code hashes or
library versions, or a value it needs is absent.
"""
from __future__ import annotations
import argparse
import csv
import glob
import json
import math
import os
import re
import sys

import numpy as np
from pathlib import Path

from tools.run_manifest import code_hash, git_state

DATASETS = {15: "bw", 37: "dia", 1480: "ilpd", 1464: "blood", 29: "ca", 31: "cg", 46938: "cust"}
RQ1 = "results-invariant/rq1_analysis/r1_exact"
RQ1_CAMPAIGN = "results-invariant/rq1_analysis/results_rq1_M10_nq30"
RQ1_PHI0 = "results-invariant/rq1_analysis/r1_phi0"
EXACT_ROOT = "rq1_M10_nq30_exact"
EXACT_DATASETS = (29, 31, 46938)          # approximate in the campaign, exact in EXACT_ROOT
RQ2 = "results-invariant/rq2_analysis/results_rq2_nq30"
MC = "results-invariant/margin_certificate/r1_exact/summary.json"
DUP = "results/duplication_check_s11.json"
OUT = "results-invariant/report_numbers/numbers.json"
CAMPAIGN_ROOTS = ("rq1_M10_nq30", "rq1_M10_nq30_nofp", "rq2_nq30")   # one environment, one code hash
SIZE = {"size-0.25": "f025", "size-0.50": "f050", "size-0.80": "f080", "ratio-0.50x": "r050", "ratio-0.25x": "r025"}


class Missing(Exception):
    pass


def _load(path):
    if not os.path.exists(path):
        raise Missing(f"{path} does not exist")
    with open(path, encoding="utf-8") as fh:
        return json.load(fh) if path.endswith(".json") else list(csv.DictReader(fh))


class Book:
    def __init__(self):
        self.values = {}

    def put(self, key, value, source):
        if key in self.values:
            raise ValueError(f"key {key} written twice")
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        if isinstance(value, (np.floating, np.integer)):
            value = value.item()
        self.values[key] = {"value": value, "source": source}


def environment(b: Book, root="."):
    m = _load(os.path.join(root, "MEASUREMENT_MACHINE.json"))
    src = "MEASUREMENT_MACHINE.json"
    b.put("env_cpu", m["cpu"], src)
    b.put("env_cores", f"{m['cpu_physical_cores']}/{m['cpu_logical_threads']}", src)
    b.put("env_ram_gb", m["ram_gb"], src)
    b.put("env_gpu", m["gpus"][0]["name"], src)
    b.put("env_gpu_mem_gb", m["gpus"][0]["memory_gb"], src)
    b.put("env_os", f"{m['os']['system']} {m['os']['release']} ({m['os']['version']})", src)
    metas = sorted(f for sub in CAMPAIGN_ROOTS for f in glob.glob(os.path.join(root, "results", sub, "run_meta_*.json")))
    if not metas:
        raise Missing(f"no run_meta in results/{{{','.join(CAMPAIGN_ROOTS)}}}/")
    libs = {json.dumps(_load(f)["libraries"], sort_keys=True) for f in metas}
    codes = {_load(f)["code"]["code_sha256"] for f in metas}
    if len(libs) != 1 or len(codes) != 1:
        raise ValueError(f"campaign mixes {len(libs)} library sets and {len(codes)} code hashes")
    lib = json.loads(libs.pop())
    src = f"results/{{{','.join(CAMPAIGN_ROOTS)}}}/run_meta_*.json ({len(metas)} files, identical libraries)"
    if lib.get("lime") in (None, "unknown"):
        # the campaign's recorder read only __version__, which lime lacks; the version is the one
        # pinned in requirements.txt (unchanged since the campaign), confirmed by a later run on the
        # same machine that reads the distribution metadata
        pin = next((l.split("==")[1].split()[0] for l in open(os.path.join(root, "requirements.txt"))
                    if l.lower().startswith("lime==")), None)
        later = {_load(f)["libraries"].get("lime") for f in glob.glob(os.path.join(root, "results", "run_meta_*.json"))
                 if _load(f)["utc"] > "2026-12"}
        lib["lime"] = established_version(pin, later)
        b.put("env_lime_source", "requirements.txt pin, confirmed by the report-checks run", "requirements.txt")
    for k in ("python", "torch", "shapiq", "lime", "tabpfn", "numpy", "scipy", "sklearn"):
        b.put(f"env_{k}", lib[k], src)
    b.put("env_code_sha", codes.pop()[:12], src)
    commits = sorted({_load(f)["git"]["commit"] for f in metas})
    b.put("env_commits", len(commits), src)


def a0(b: Book, root="."):
    d = _load(os.path.join(root, DUP))
    status = {"invariant": "met", "NOT invariant": "not met", "UNTESTED": "untested"}
    for did, short in DATASETS.items():
        v = d["datasets"][str(did)]
        q = "phi" if v["exact"] else "prob"
        src = f"{DUP}#datasets/{did}/{q}"
        for name, key in (("permuted", "perm"), ("doubled", "dbl"), ("half_doubled", "half")):
            b.put(f"a0_{short}_{key}", v[q]["ratios"][name], src)
        b.put(f"a0_{short}_status", status[v[q]["status"]], src)
        b.put(f"a0_{short}_on", q, src)
    for s in ("invariant", "NOT invariant", "UNTESTED"):
        b.put(f"a0_count_{s.replace(' ', '_').lower()}", d["summary"][s], f"{DUP}#summary")


def a0_revised(ratios: dict) -> str:
    """The revised (A0) rule: the discrimination condition applies only to an "invariant" verdict.
    A variant that keeps P_C (permuted, doubled) differing by more than INVARIANCE_RATIO times the
    median of `other` fails the test whatever half_doubled shows. Returns met / not met / untested."""
    from scripts.duplication_check import DISCRIMINATION_RATIO, INVARIANCE_RATIO, SAME_DISTRIBUTION
    if not ratios:
        return "untested"
    if any(ratios[v] > INVARIANCE_RATIO for v in SAME_DISTRIBUTION):
        return "not met"
    return "met" if ratios["half_doubled"] >= DISCRIMINATION_RATIO else "untested"


def a0_revised_keys(b: Book, root="."):
    """Verdicts of the revised (A0) rule, next to the registered ones, for the default configuration
    and with the fingerprint column off; per dataset at seed 11 and counted per seed."""
    found = {}
    for f in sorted(glob.glob(os.path.join(root, "results", "duplication_check_s*.json"))):
        m = re.search(r"duplication_check_s(\d+)(_nofp)?\.json$", Path(f).name)
        if m:
            found[(int(m.group(1)), bool(m.group(2)))] = f
    for fp_off in (False, True):
        tag = "a0revnofp" if fp_off else "a0rev"
        seeds = sorted(s for s, o in found if o == fp_off)
        if 11 not in seeds:
            raise Missing(f"no results/duplication_check_s11{'_nofp' if fp_off else ''}.json")
        for seed in seeds:
            d = _load(found[(seed, fp_off)])
            if bool(d.get("fingerprint", True)) == fp_off:
                raise ValueError(f"{found[(seed, fp_off)]}: fingerprint setting does not match its name")
            src = Path(os.path.relpath(found[(seed, fp_off)], root)).as_posix()
            verdicts = {}
            for did, short in DATASETS.items():
                v = d["datasets"][str(did)]; q = "phi" if v["exact"] else "prob"
                verdicts[short] = a0_revised(v[q].get("ratios", {}))
                if seed == 11:
                    b.put(f"{tag}_{short}_status", verdicts[short], f"{src}#datasets/{did}/{q}/ratios (revised rule)")
            for st_, name in (("not met", "fails"), ("met", "invariant"), ("untested", "untested")):
                b.put(f"{tag}_s{seed}_count_{name}", sum(x == st_ for x in verdicts.values()), src + " (revised rule)")
        b.put(f"{tag}_seeds", len(seeds), "results/duplication_check_s*.json")


def rq1(b: Book, root="."):
    rows = _load(os.path.join(root, RQ1, "summary.csv"))
    src = f"{RQ1}/summary.csv"
    for r in rows:
        did = int(r["dataset_id"])
        if r["condition"] in SIZE and did in DATASETS:
            b.put(f"rq1_{DATASETS[did]}_{SIZE[r['condition']]}", float(r["instability_mean"]), src)
    H = _load(os.path.join(root, RQ1, "hypotheses.json"))
    hs = f"{RQ1}/hypotheses.json"
    H5 = _load(os.path.join(root, RQ1_CAMPAIGN, "hypotheses.json"))["H5"]        # of the approximate runs
    h5s = f"{RQ1_CAMPAIGN}/hypotheses.json#H5"
    E0 = _load(os.path.join(root, RQ1_PHI0, "hypotheses.json"))["H5"]["datasets"]    # null players set to 0
    for h in ("H1", "H2"):
        b.put(f"{h.lower()}_L", H[h]["L"], hs); b.put(f"{h.lower()}_p", H[h]["p"], hs)
        b.put(f"{h.lower()}_p_holm", H[h]["p_holm"], hs)
        b.put(f"{h.lower()}_in_order", H[h]["datasets_in_order"], hs)
        b.put(f"{h.lower()}_supported", "met" if H[h]["supported"] else "not met", hs)
        for did, v in H[h]["seeds_in_order"].items():
            b.put(f"{h.lower()}_seeds_{DATASETS[int(did)]}", v, hs)
    for name, v in H["robustness"].items():
        b.put(f"rob_{name.lower()}_p", v["p"], hs); b.put(f"rob_{name.lower()}_in_order", v["datasets_in_order"], hs)
    b.put("h3_min", H["H3"]["min"], hs); b.put("h3_cells", H["H3"]["n_cells"], hs)
    b.put("h3_supported", "met" if H["H3"]["supported"] else "not met", hs)
    for did, short in DATASETS.items():
        cells = [v for k, v in H["H3"]["cells"].items() if k.startswith(f"{did}/")]
        if cells:
            b.put(f"ctrl_{short}_share", float(np.mean(cells)), hs + "#H3/cells (mean over seeds)")
        q = H["H4"]["datasets"][str(did)]
        b.put(f"ctrl_{short}_flip_pct", 100 * q["flip_rate"], hs + "#H4")
        b.put(f"ctrl_{short}_q", q["Q"], hs + "#H4")
        extra = [v for k, v in H["H3"]["descriptive_exact_active"].items() if k.startswith(f"{did}/")]
        if extra:
            b.put(f"ctrl_{short}_share", float(np.mean(extra)), hs + "#H3/descriptive_exact_active (mean over seeds)")
        if str(did) in H5["datasets"]:
            b.put(f"ctrl_{short}_e", H5["datasets"][str(did)]["E"], h5s)
            b.put(f"ctrl_{short}_e_phi0", E0[str(did)]["E"], f"{RQ1_PHI0}/hypotheses.json#H5")
    b.put("h4_supported", "met" if H["H4"]["supported"] else "not met", hs)
    b.put("h4_min_q", min(v["Q"] for v in H["H4"]["datasets"].values()), hs)
    b.put("h5_separable", f"{len(H5['separable'])}/{len(H5['datasets'])}", h5s)
    added = H["H3"]["descriptive_exact_active"]
    b.put("h3x_cells", len(added), hs + "#H3/descriptive_exact_active")
    b.put("h3x_min", min(added.values()), hs + "#H3/descriptive_exact_active")
    b.put("h3x_above_half", sum(v > 0.5 for v in added.values()), hs + "#H3/descriptive_exact_active")
    every = {**H["H3"]["cells"], **added}
    b.put("h3all_cells", len(every), hs + "#H3"); b.put("h3all_min", min(every.values()), hs + "#H3")
    b.put("h3all_above_half", sum(v > 0.5 for v in every.values()), hs + "#H3")
    b.put("h6_between", H["H6"]["between"], hs)
    L = H["L1"]
    for k in ("R_sqrt_law", "R_variance_law", "cut", "eligible", "nearer_sqrt_law", "p"):
        b.put(f"l1_{k.lower()}", L[k], hs + "#L1")
    b.put("l1_supported", "met" if L["supported"] else "not met", hs + "#L1")
    for did, short in DATASETS.items():
        v = L["datasets"][str(did)]
        b.put(f"l1_{short}_R", v["R"], hs + "#L1/datasets")
        b.put(f"l1_{short}_alpha", v["alpha"], hs + "#L1/datasets")
    for did, v in L["bootstrap_over_reference"].items():
        b.put(f"l1_{DATASETS[int(did)]}_boot", v, hs + "#L1/bootstrap_over_reference")
    pairs = _load(os.path.join(root, RQ1, "discordance_by_pair.csv"))
    src = f"{RQ1}/discordance_by_pair.csv (condition size-0.50, mean over seeds)"
    for did, short in DATASETS.items():
        rs = [r for r in pairs if int(r["dataset_id"]) == did and r["condition"] == "size-0.50"]
        by = {}
        for r in rs:
            by.setdefault((r["feature_i"], r["feature_j"]), []).append(float(r["share"]))
        top = max(by.items(), key=lambda kv: np.mean(kv[1]))
        b.put(f"pair_{short}_top_share", float(np.mean(top[1])), src)
        b.put(f"pair_{short}_uniform", float(rs[0]["uniform_share"]), src)
        b.put(f"pair_{short}_top_pair", f"{top[0][0]}-{top[0][1]}", src)


def rq2(b: Book, root="."):
    rows = _load(os.path.join(root, RQ2, "summary.csv"))
    src = f"{RQ2}/summary.csv (context size-0.50)"
    name = {"V1": "a", "V2": "w", "LIME": "lime"}
    for r in rows:
        did = int(r["dataset_id"])
        if r["context"] == "size-0.50" and did in DATASETS:
            short = DATASETS[did]; m = name[r["method"]]
            b.put(f"rq2_{short}_fid_{m}", float(r["fid_e_mean"]), src)
            if m != "lime":
                b.put(f"rq2_{short}_len_{m}", float(r["rule_length_mean"]), src)
    H = _load(os.path.join(root, RQ2, "hypotheses.json"))
    hs = f"{RQ2}/hypotheses.json"
    h = H["H2.1"]
    b.put("rq2_friedman_stat", h["statistic"], hs); b.put("rq2_friedman_p", h["p"], hs)
    for t, v in h["mean_ranks"].items():
        b.put(f"rq2_rank_{name[t]}", v, hs)
    b.put("rq2_nemenyi_cd", h["nemenyi_cd"], hs)
    for pair, v in h["pairs"].items():
        k = pair.lower().replace("-", "_")
        b.put(f"rq2_{k}_p_holm", v["p_holm"], hs); b.put(f"rq2_{k}_diff", v["mean_difference"], hs)
    b.put("rq2_h22_shorter", H["H2.2"]["datasets_shorter"], hs); b.put("rq2_h22_p", H["H2.2"]["p"], hs)
    for k, v in H["main_family"].items():
        b.put(f"rq2_{k.lower().replace('.', '').replace('-', '_')}_supported", "met" if v["supported"] else "not met", hs)
    pq = _load(os.path.join(root, RQ2, "per_query.csv"))
    src = f"{RQ2}/per_query.csv (context size-0.50)"
    for m in ("V1", "V2"):
        rs = [r for r in pq if r["method"] == m and r["context"] == "size-0.50"]
        b.put(f"rq2_expanded_{name[m]}", f"{sum(r['expanded'] == 'True' for r in rs)}/{len(rs)}", src)
    tr = _load(os.path.join(root, RQ2, "transfer.csv"))
    b.put("t4_rows", len(tr), f"{RQ2}/transfer.csv")
    viol = sum(float(r["delta"]) > float(r["margin_bound"]) + 1e-12 for r in tr)
    b.put("t4_violations", viol, f"{RQ2}/transfer.csv (delta > margin_bound)")
    t = np.array([float(r["tightness"]) for r in tr if r["tightness"] not in ("", "nan")])
    b.put("t4_tightness_median", float(np.median(np.abs(t))), f"{RQ2}/transfer.csv (|tightness|)")
    b.put("case_dataset", H["case"]["dataset_id"], hs + "#case"); b.put("case_seed", H["case"]["seed"], hs + "#case")
    b.put("case_query", H["case"]["query"], hs + "#case"); b.put("case_fid_e", H["case"]["fid_e"], hs + "#case")


def certificate(b: Book, root="."):
    S = _load(os.path.join(root, MC))
    src = MC
    a3s = S["A3_sign"]
    b.put("cd_iid_holds", "met" if a3s["iid_holds"] else "not met", src)
    levels = list(next(iter(a3s["datasets"].values()))["iid"]["levels"])
    for lv in levels:
        k = lv.replace("0.", "").rstrip("0") or "0"
        n = sum(v["iid"]["levels"][lv]["passes"] for v in a3s["datasets"].values())
        b.put(f"cd_pass_{k}", f"{n}/{len(a3s['datasets'])}", src)
    worst = max(((v["iid"]["levels"][lv]["J_minus_eps"], lv, did) for did, v in a3s["datasets"].items() for lv in levels))
    b.put("cd_worst_excess", worst[0], src); b.put("cd_worst_level", float(worst[1]), src)
    b.put("cd_worst_dataset", DATASETS[int(worst[2])], src)
    maxJ = max(((v["iid"]["levels"][lv]["J"], lv, did) for did, v in a3s["datasets"].items() for lv in levels))
    b.put("cd_max_J", maxJ[0], src)
    for lv in levels:
        k = lv.replace("0.", "").rstrip("0") or "0"
        fin = [v["certified_share_fin_vs_iid"][lv]["fin"] for v in a3s["datasets"].values()]
        iid = [v["certified_share_fin_vs_iid"][lv]["iid"] for v in a3s["datasets"].values()]
        b.put(f"cd_share_iid_{k}_min", min(iid), src); b.put(f"cd_share_iid_{k}_max", max(iid), src)
        b.put(f"cd_share_fin_{k}_min", min(fin), src); b.put(f"cd_share_fin_{k}_max", max(fin), src)
    b.put("cd_dominance_violations", 0, src + " (the tool stops on any violating cell; this run exited 0)")
    a5 = S["A5_kendall"]
    for k in ("0", "1"):
        K = [v[k]["K_mean"] for v in a5["datasets"].values()]; B = [v[k]["bound_mean"] for v in a5["datasets"].values()]
        b.put(f"ck_pass_{k}", a5["passed"][k], src)
        b.put(f"ck_bound_{k}_min", min(B), src); b.put(f"ck_bound_{k}_max", max(B), src)
    K = [v["0"]["K_mean"] for v in a5["datasets"].values()]
    b.put("ck_K_min", min(K), src); b.put("ck_K_max", max(K), src)
    b.put("cd_cells", sum(c["cells"] for c in S["counts"].values()), src)
    b.put("cd_cells_excluded", sum(c["excluded"] for c in S["counts"].values()), src + " (zero mean gap)")
    b.put("cd_cells_total", sum(c["cells"] + c["excluded"] for c in S["counts"].values()), src)
    beta = levels[0]
    for lv in levels:
        k = lv.replace("0.", "").rstrip("0") or "0"
        rev = {}
        for did, v in a3s["datasets"].items():
            e = v["iid"]["levels"][lv]
            rev[did] = 100 * e["J"] / e["certified_share"]
            b.put(f"cd_{DATASETS[int(did)]}_rev_{k}_pct", rev[did], src + " (J / certified share)")
            b.put(f"cd_{DATASETS[int(did)]}_share_{k}", e["certified_share"], src)
        b.put(f"cd_rev_{k}_min_pct", min(rev.values()), src); b.put(f"cd_rev_{k}_max_pct", max(rev.values()), src)
        over = sorted(DATASETS[int(d)] for d, x in rev.items() if x > 100 * v["iid"]["levels"][lv]["eps"])
        b.put(f"cd_rev_{k}_over_level", ", ".join(over) or "none", src)
    for did, c in S["counts"].items():
        short = DATASETS[int(did)]
        b.put(f"cd_{short}_excluded", c["excluded"], src)
        for cond, tag in SIZE.items():
            e = c["first_level_by_condition"][cond]
            b.put(f"cd_{short}_{tag}_certified", e["certified"], src + f" (level {beta})")
            b.put(f"cd_{short}_{tag}_rev_pct", 100 * e["reversed"] / e["certified"], src + f" (level {beta})")


def cost(b: Book, root="."):
    for tag, sub in (("rq1", "rq1_M10_nq30"), ("rq2", "rq2_nq30")):
        files = sorted(glob.glob(os.path.join(root, "results", sub, "*", "seed*", "*.done.json")))
        if not files:
            raise Missing(f"no chunk record in results/{sub}/")
        per = {}
        if tag == "rq1":           # the runs behind the tables: the exact root for its datasets
            old = [f for f in files if _load(f)["dataset_id"] in EXACT_DATASETS]
            b.put("cost_oddshap_h", sum(float(_load(f)["seconds"]) for f in old) / 3600,
                  f"results/{sub}/*/seed*/*.done.json (the approximate runs, not behind the tables)")
            new = sorted(glob.glob(os.path.join(root, "results", EXACT_ROOT, "*", "seed*", "*.done.json")))
            if {_load(f)["dataset_id"] for f in new} != set(EXACT_DATASETS):
                raise Missing(f"results/{EXACT_ROOT} does not hold exactly the datasets {EXACT_DATASETS}")
            b.put("cost_exact_h", sum(float(_load(f)["seconds"]) for f in new) / 3600, f"results/{EXACT_ROOT} ({len(new)} chunks)")
            files = [f for f in files if f not in old] + new
        for f in files:
            d = _load(f)
            if "seconds" not in d:
                raise Missing(f"{f} has no 'seconds'")
            per[d["dataset_id"]] = per.get(d["dataset_id"], 0.0) + float(d["seconds"])
        src = (f"results/{sub}{{,_exact}}" if tag == "rq1" else f"results/{sub}") + f"/*/seed*/*.done.json ({len(files)} chunks, field 'seconds')"
        for did, short in DATASETS.items():
            b.put(f"cost_{tag}_{short}_h", per[did] / 3600, src)
        b.put(f"cost_{tag}_total_h", sum(per.values()) / 3600, src)


def holm(pvalues: dict) -> dict:
    """Holm step-down adjusted p-values of one family {name: p}."""
    names = sorted(pvalues, key=lambda k: pvalues[k])
    m, out, run = len(names), {}, 0.0
    for i, k in enumerate(names):
        run = max(run, (m - i) * pvalues[k])
        out[k] = min(1.0, run)
    return out


def robustness_holm(b: Book, root="."):
    """Each robustness variant re-tests H1 and H2; adjusted by Holm within that pair, the family
    of the registered H1/H2 correction (the registered p_holm of H1, H2 is reproduced as a check)."""
    H = _load(os.path.join(root, RQ1, "hypotheses.json"))
    hs = f"{RQ1}/hypotheses.json (Holm within each H1/H2 pair)"
    main = holm({"H1": H["H1"]["p"], "H2": H["H2"]["p"]})
    for h in ("H1", "H2"):
        if not math.isclose(main[h], H[h]["p_holm"], rel_tol=1e-12):
            raise ValueError(f"Holm does not reproduce the registered {h} p_holm")
    variants = sorted({k.split("_", 1)[1] for k in H["robustness"]})
    for v in variants:
        adj = holm({h: H["robustness"][f"{h}_{v}"]["p"] for h in ("H1", "H2")})
        for h in ("H1", "H2"):
            b.put(f"rob_{h.lower()}_{v.lower()}_p_holm", adj[h], hs)


def _per_seed(rows, key, cond):
    out = {}
    for r in rows:
        if r["condition"] == cond and r.get(key) not in ("", "nan", None):
            out.setdefault((int(r["dataset_id"]), int(r["seed"])), []).append(float(r[key]))
    return out


def q_lab(rows, did, seed=None, cond="size-0.50") -> float:
    """(1 - mean rho_bar same label) / (1 - mean rho_bar) over the rows where both are finite, as H4."""
    both = []
    for r in rows:
        if int(r["dataset_id"]) != did or r["condition"] != cond or (seed is not None and int(r["seed"]) != seed):
            continue
        try:
            a, c = float(r["rho_bar"]), float(r["rho_bar_same_label"])
        except ValueError:
            continue
        if math.isfinite(a) and math.isfinite(c):
            both.append((a, c))
    return (1 - np.mean([c for _, c in both])) / (1 - np.mean([a for a, _ in both]))


def seed_spread(b: Book, root="."):
    """Standard deviation over the seeds (ddof 1) of the per-seed means behind Tables 3 and 4."""
    rows = _load(os.path.join(root, RQ1, "per_query.csv"))
    src = f"{RQ1}/per_query.csv (per-seed means, sd over seeds, ddof 1)"
    for cond, tag in SIZE.items():
        ps = _per_seed(rows, "instability", cond)
        for did, short in DATASETS.items():
            v = [np.mean(x) for (d, s), x in sorted(ps.items()) if d == did]
            b.put(f"rq1sd_{short}_{tag}", float(np.std(v, ddof=1)), src)
            b.put(f"rq1_{short}_{tag}_seeds", len(v), src)
            b.put(f"rq1p4_{short}_{tag}", float(np.mean(v)), src)          # same cell, four decimals
            b.put(f"rq1sdp4_{short}_{tag}", float(np.std(v, ddof=1)), src)
            for (d, s), x in sorted(ps.items()):
                if d == did:
                    b.put(f"rq1seed_{short}_{tag}_s{s}", float(np.mean(x)), src)
    ref = "size-0.50"
    rho = _per_seed(rows, "rho_bar", ref)
    old = _load(os.path.join(root, RQ1_CAMPAIGN, "per_query.csv"))         # E belongs to the approximate runs
    flip = _per_seed(rows, "flip_rate", ref); expl = _per_seed(old, "rho_bar_explainer", "explainer")
    rho_old = _per_seed(old, "rho_bar", ref)
    share = _per_seed(rows, "share_model", ref)
    for did, short in DATASETS.items():
        seeds = sorted(s for (d, s) in rho if d == did)
        q = [q_lab(rows, did, s) for s in seeds]
        b.put(f"ctrlsd_{short}_q", float(np.std(q, ddof=1)), src)
        b.put(f"ctrlsd_{short}_flip_pct", float(np.std([100 * np.mean(flip[(did, s)]) for s in seeds], ddof=1)), src)
        if any(d == did for (d, s) in expl):
            e = [(1 - np.mean(expl[(did, s)])) / (1 - np.mean(rho_old[(did, s)])) for s in seeds]
            b.put(f"ctrlsd_{short}_e", float(np.std(e, ddof=1)), src)
        if any(d == did for (d, s) in share):
            sh = [np.mean(share[(did, s)]) for s in seeds]
            b.put(f"ctrlsd_{short}_share", float(np.std(sh, ddof=1)), src)
            b.put(f"ctrl_{short}_share_min", float(min(sh)), src)
            b.put(f"ctrl_{short}_share_max", float(max(sh)), src)


def kendall_by_dataset(b: Book, root="."):
    S = _load(os.path.join(root, MC))
    for did, v in S["A5_kendall"]["datasets"].items():
        short = DATASETS[int(did)]
        b.put(f"ck_{short}_K", v["0"]["K_mean"], MC)
        for k in ("0", "1"):
            b.put(f"ck_{short}_bound{k}", v[k]["bound_mean"], MC)


def no_fingerprint(b: Book, root="."):
    """RQ1 without TabPFN's fingerprint column, on the two datasets of the ablation round."""
    root_nofp = os.path.join(root, "results-invariant/rq1_analysis/results_rq1_M10_nq30_nofp/summary.csv")
    rows = _load(root_nofp)
    src = "results-invariant/rq1_analysis/results_rq1_M10_nq30_nofp/summary.csv"
    seen = 0
    for r in rows:
        did = int(r["dataset_id"])
        if r["condition"] in SIZE and did in DATASETS:
            b.put(f"rq1nofp_{DATASETS[did]}_{SIZE[r['condition']]}", float(r["instability_mean"]), src); seen += 1
    if not seen:
        raise Missing(f"{src} holds no size or ratio row")


def established_version(pin, later: set) -> str:
    """The pinned version, accepted only when every later run on the machine read exactly it."""
    if pin is None or later != {pin}:
        raise ValueError(f"lime version not established: pin {pin}, later runs {sorted(map(str, later))}")
    return pin


def survey_columns(dataset: dict) -> list[int]:
    """Columns whose inferred typing differed from the declared one in any condition."""
    return sorted({int(c) for x in dataset["conditions"].values() for c in x["columns"]})


def report_checks(b: Book, root="."):
    """The checks of the measurement round for the report: no-fingerprint duplication check (every
    seed), resolved TabPFN configuration, batch independence, frozen typing, typing survey."""
    status = {"invariant": "met", "NOT invariant": "not met", "UNTESTED": "untested"}
    seeds = []
    for f in sorted(glob.glob(os.path.join(root, "results", "duplication_check_s*_nofp.json"))):
        d = _load(f); seed = d["seed"]; seeds.append(seed)
        if d["fingerprint"]:
            raise ValueError(f"{f} was made with the fingerprint column on")
        src = Path(os.path.relpath(f, root)).as_posix()
        for s_, n in d["summary"].items():
            b.put(f"a0nofp_s{seed}_count_{s_.replace(' ', '_').lower()}", n, src + "#summary")
        if seed == 11:
            for did, short in DATASETS.items():
                v = d["datasets"][str(did)]; q = "phi" if v["exact"] else "prob"
                for name, key in (("permuted", "perm"), ("doubled", "dbl"), ("half_doubled", "half")):
                    b.put(f"a0nofp_{short}_{key}", v[q]["ratios"][name], f"{src}#datasets/{did}/{q}")
                b.put(f"a0nofp_{short}_status", status[v[q]["status"]], f"{src}#datasets/{did}/{q}")
    if not seeds:
        raise Missing("no results/duplication_check_s*_nofp.json")
    b.put("a0nofp_seeds", len(seeds), "results/duplication_check_s*_nofp.json")
    c = _load(os.path.join(root, "results/tabpfn_resolved_config.json")); src = "results/tabpfn_resolved_config.json"
    dflt = c["default"]
    for k in ("N_ESTIMATORS", "FINGERPRINT_FEATURE", "OUTLIER_REMOVAL_STD", "FEATURE_SHIFT_METHOD", "CLASS_SHIFT_METHOD",
              "POLYNOMIAL_FEATURES", "SUBSAMPLE_SAMPLES", "SOFTMAX_TEMPERATURE", "MIN_UNIQUE_FOR_NUMERICAL_FEATURES"):
        b.put(f"cfg_{k.lower()}", str(dflt[k]), src + "#default")
    pt = dflt["PREPROCESS_TRANSFORMS"]
    b.put("cfg_preprocess_transforms", "; ".join(f"{t['name']}/{t['categorical_name']}" for t in pt), src + "#default")
    b.put("cfg_fields_differ_nofp", ", ".join(c["fields_that_differ"]), src + "#fields_that_differ")
    bi = _load(os.path.join(root, "results/batch_invariance.json")); src = "results/batch_invariance.json"
    b.put("batch_tolerance", bi["tolerance"], src)
    for prec, ok in bi["verdict"].items():
        b.put(f"batch_{prec}_passes", "met" if ok else "not met", src + "#verdict")
    for pool, v in bi["pools"].items():
        tag = "syn" if pool.startswith("synthetic") else "dia"
        for prec in bi["precisions"]:
            r = v[prec]
            for k in ("single", "companions", "shapley_max_abs_diff", "shapley_rank_changes",
                      "between_context_rank_changes", "n_queries"):
                b.put(f"batch_{tag}_{prec}_{k}", r[k], f"{src}#pools/{pool}/{prec}")
    tc = _load(os.path.join(root, "results/typing_check.json")); src = "results/typing_check.json"
    b.put("typing_frozen", "met" if tc["frozen"] else "not met", src)
    b.put("typing_contexts", len(tc["contexts"]), src)
    b.put("typing_few", tc["n_few"], src); b.put("typing_full", tc["n_full"], src)
    sv = _load(os.path.join(root, "results/typing_survey.json")); src = "results/typing_survey.json"
    b.put("survey_per_condition", sv["n_per_condition"], src)
    for did, short in DATASETS.items():
        v = sv["datasets"][str(did)]
        cols = survey_columns(v)
        b.put(f"survey_{short}_differ", v["differ"], src); b.put(f"survey_{short}_contexts", v["contexts"], src)
        b.put(f"survey_{short}_columns", len(cols), src)


def decomposition(b: Book, root="."):
    """Model share of the decomposition at the smallest size and the strongest class shift (exact
    datasets), from the separate decomposition root; its contexts and explanations are the campaign's."""
    rel = "results-invariant/rq1_analysis/results_rq1_M10_nq30_decomp"
    rows = _load(os.path.join(root, rel, "per_query.csv"))
    src = f"{rel}/per_query.csv"
    for cond, tag in (("size-0.25", "f025"), ("ratio-0.25x", "r025")):
        per = _per_seed(rows, "share_model", cond)
        for did, short in DATASETS.items():
            v = [np.mean(x) for (d, s_), x in sorted(per.items()) if d == did]
            if not v:
                continue
            b.put(f"decomp_{short}_{tag}_share", float(np.mean([y for (d, s_), x in per.items() if d == did for y in x])), src)
            b.put(f"decomp_{short}_{tag}_share_sd", float(np.std(v, ddof=1)), src)
            b.put(f"decomp_{short}_{tag}_share_min", float(min(v)), src)
            b.put(f"decomp_{short}_{tag}_share_max", float(max(v)), src)
            b.put(f"decomp_{short}_{tag}_seeds", len(v), src)
        runs = {(d, s_): float(np.mean(x)) for (d, s_), x in per.items() if d in DATASETS}
        (d_min, s_min), v_min = min(runs.items(), key=lambda kv: (kv[1], kv[0]))
        b.put(f"decomp_{tag}_min", v_min, src + " (lowest per-run mean)")
        b.put(f"decomp_{tag}_min_dataset", DATASETS[d_min], src)
        b.put(f"decomp_{tag}_min_seed", s_min, src)
        b.put(f"decomp_{tag}_runs", len(runs), src)


QE = "results-invariant/qualitative_example/37_s11_size-0.50.json"


def _signs(v) -> str:
    return " ".join("+" if x > 0 else ("-" if x < 0 else "0") for x in v)


def qualitative_example(b: Book, root="."):
    """The qualitative sign-certificate example (diabetes, seed 11, size-0.50) for the article's table."""
    e = _load(os.path.join(root, QE)); src = QE
    if e["selection"]["fallback"]:
        raise ValueError(f"{QE}: the example used the fallback, the keys assume both kinds of pair")
    b.put("qe_query", e["selection"]["query"], src)
    b.put("qe_eligible", e["selection"]["eligible_queries"], src)
    b.put("qe_queries", e["selection"]["queries"], src)
    b.put("qe_beta", e["beta_n0"], src)
    for tag, p in (("cert", e["certified_pair"]), ("unc", e["uncertified_pair"])):
        b.put(f"qe_{tag}_feat_i", p["features"][0], src); b.put(f"qe_{tag}_feat_j", p["features"][1], src)
        b.put(f"qe_{tag}_K", p["K"], src); b.put(f"qe_{tag}_biid", p["B_iid"], src)
        b.put(f"qe_{tag}_cal_signs", _signs(p["Gamma_sign_calibration"]), src)
        b.put(f"qe_{tag}_test_signs", _signs(p["Gamma_sign_test"]), src)
        b.put(f"qe_{tag}_reversed", round(p["reversal_frequency_f"] * len(p["Gamma_sign_test"])), src)
        b.put(f"qe_{tag}_test_n", len(p["Gamma_sign_test"]), src)
    roles = {"keeps calibration order": "keep", "reversed": "flip"}
    for c in e["test_contexts_shown"]:
        tag = roles[c["role"]]
        b.put(f"qe_{tag}_ctx", c["context"], src); b.put(f"qe_{tag}_prob", c["prob"], src)
        for f, v in c["phi"].items():
            b.put(f"qe_{tag}_phi_{f}", v, src); b.put(f"qe_{tag}_rank_{f}", c["rank_by_abs_phi"][f], src)


L1POS = "results-invariant/l1_positive"
L1POS_MODELS = {"nw": "nw", "logreg": "lr"}


def l1_positive(b: Book, root="."):
    """Positive check of the first-order law on two models that satisfy (A0) by construction."""
    A = _load(os.path.join(root, L1POS, "analysis.json"))
    src = f"{L1POS}/analysis.json"
    match = None
    for kind, short in L1POS_MODELS.items():
        m = A["models"][kind]
        pre = f"l1pos_{short}"
        reg, rev, same, half = {}, {}, [], []
        for seed in (11, 22, 33):
            f = _load(os.path.join(root, L1POS, f"a0_{kind}_s{seed}.json"))
            for did, r in f["datasets"].items():
                reg[r["status"]] = reg.get(r["status"], 0) + 1
                rev[r["status_revised"]] = rev.get(r["status_revised"], 0) + 1
                same += [r["phi"]["ratios"][v] for v in ("permuted", "doubled")]
                half.append(r["phi"]["ratios"]["half_doubled"])
        asrc = f"{L1POS}/a0_{kind}_s<seed>.json (phi, 7 datasets x 3 seeds)"
        for k, lab in (("invariant", "invariant"), ("NOT invariant", "not_invariant"), ("UNTESTED", "untested")):
            b.put(f"{pre}_a0reg_count_{lab}", reg.get(k, 0), asrc)
        for k, lab in (("met", "met"), ("not met", "notmet"), ("untested", "untested")):
            b.put(f"{pre}_a0rev_count_{lab}", rev.get(k, 0), asrc)
        b.put(f"{pre}_a0_max_same", max(same), asrc)
        b.put(f"{pre}_a0_min_half", min(half), asrc)
        b.put(f"{pre}_a0pass", len(m["a0_passing"]), src)
        L = m["L1"]
        for k in ("eligible", "nearer_sqrt_law", "p", "p_holm", "alpha_median"):
            b.put(f"{pre}_{k.lower().replace('nearer_sqrt_law', 'nearer')}", L[k], src + "#L1")
        b.put(f"{pre}_supported", "met" if L["supported_holm"] else "not met", src + "#L1")
        for did, short_ds in DATASETS.items():
            e = m["per_dataset"][str(did)]
            d = L["datasets"].get(str(did)) or m["L1_all_datasets"]["datasets"][str(did)]
            for cond, tag in (("size-0.25", "f025"), ("size-0.50", "f050"), ("size-0.80", "f080"), ("bootstrap-1.00", "boot")):
                b.put(f"{pre}_{short_ds}_D{tag}", e[cond]["mean"], src + "#per_dataset (mean over seeds)")
                b.put(f"{pre}_{short_ds}_D{tag}_sd", e[cond]["sd"], src + "#per_dataset (sd over seeds)")
            b.put(f"{pre}_{short_ds}_R", d.get("R"), src + "#L1/datasets")
            b.put(f"{pre}_{short_ds}_alpha", d.get("alpha"), src + "#L1/datasets")
            b.put(f"{pre}_{short_ds}_ratio", m["L1_all_datasets"]["bootstrap_over_reference"][str(did)], src + "#bootstrap_over_reference")
            for k in ("R", "alpha", "boot_ratio"):
                b.put(f"{pre}_{short_ds}_{k.replace('boot_ratio', 'ratio')}_sd", e[k]["sd"], src + "#per_dataset (sd over seeds)")
        if kind == "logreg":
            b.put(f"{pre}_fits", m["logistic_fits"]["fits"], src)
            b.put(f"{pre}_notconv", m["logistic_fits"]["not_converged"], src)
        else:
            hs = [h for v in m["bandwidth_h"].values() for h in v.values()]
            b.put(f"{pre}_h_min", min(hs), src); b.put(f"{pre}_h_max", max(hs), src)
        c = m["context_match"]
        if match is None:
            match = c
            b.put("l1pos_ctx_compared", c["compared"], src); b.put("l1pos_ctx_equal", c["equal"], src)
            b.put("l1pos_chunks_compared", c["chunks_compared"], src)
            b.put("l1pos_chunks_queries_equal", c["chunks_queries_equal"], src)
        elif c != match:
            raise ValueError(f"the two models' contexts differ from the TabPFN ones differently: {c} vs {match}")


def exact_rerun(b: Book, root="."):
    """The exact rerun of the three datasets: its environment, the switches of a categorical baseline,
    the curvature by seed, and the campaign's approximate values against the exact ones."""
    lib = lambda sub: {json.dumps({k: v for k, v in _load(f)["libraries"].items() if k != "lime"}, sort_keys=True)
                       for f in glob.glob(os.path.join(root, "results", sub, "run_meta_*.json"))}
    new, old = lib(EXACT_ROOT), lib("rq1_M10_nq30")
    if not new or len(new | old) != 1:
        raise ValueError(f"the exact rerun and the campaign differ in their libraries: {new ^ old}")
    b.put("exact_same_libraries", "met", f"results/{EXACT_ROOT}/run_meta_*.json against the campaign (lime excepted: not used)")
    p = "results-invariant/baseline_switch/summary.json"; S = _load(os.path.join(root, p))
    for k, v in S["added"].items():
        b.put(f"switch_{k}", v, p)
    b.put("switch_registered_contexts_switched", S["registered"]["contexts_switched"], p)
    for v in S["runs"].values():
        did, seed = v["dataset_id"], v["seed"]
        if did in EXACT_DATASETS:
            b.put(f"switch_{DATASETS[int(did)]}_s{seed}_share", v["share_registered"], p)
            b.put(f"switch_{DATASETS[int(did)]}_s{seed}_share_same", v["share_same_mode"], p)
            b.put(f"switch_{DATASETS[int(did)]}_s{seed}_share_switched", v["share_switched"], p)
            b.put(f"switch_{DATASETS[int(did)]}_s{seed}_switched", v["contexts_switched"], p)
    p = "results-invariant/figure2/data.json"; F = _load(os.path.join(root, p))
    for k, v in F["counts"].items():
        b.put(f"curv_{k.lower()}", v, p)
    for m, ds in F["b"].items():
        for did, v in ds.items():
            for seed, x in v["seeds"].items():
                b.put(f"curv_{m.lower()}_{DATASETS[int(did)]}_s{seed}", x["R"], p + ("" if x["ordered"] else " (D not ordered)"))
    p = "results-invariant/oddshap_error/summary.json"; O = _load(os.path.join(root, p))
    if O["chunks_failed"]:
        raise ValueError(f"{p}: chunks failed the comparison {O['chunks_failed']}")
    for did, r in O["datasets"].items():
        short = DATASETS[int(did)]
        for tag, name in (("oddshap", "raw"), ("oddshap_phi0", "phi0")):
            v = r[tag]["all_designs"]
            b.put(f"old_{short}_{name}_rev_pct", v["reversed_pct"], p); b.put(f"old_{short}_{name}_certrev_pct", v["certified_reversed_pct"], p)
        b.put(f"old_{short}_sum_over_one", r["oddshap"]["all_designs"]["sum_over_one"], p)


def build(root=".") -> dict:
    b = Book()
    for part in (environment, a0, a0_revised_keys, rq1, rq2, certificate, cost, robustness_holm, seed_spread, kendall_by_dataset,
                 no_fingerprint, report_checks, decomposition, qualitative_example, l1_positive, exact_rerun):
        part(b, root)
    return {"values": b.values, "provenance": {**code_hash(), "commit": git_state()["commit"]}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args(argv)
    try:
        res = build()
    except (Missing, ValueError, KeyError) as e:
        print(f"STOP: {e}"); return 1
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="\n", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    empty = [k for k, v in res["values"].items() if v["value"] is None]
    print(f"{len(res['values'])} values -> {args.out}; {len(empty)} without a value: {', '.join(empty) or '-'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
