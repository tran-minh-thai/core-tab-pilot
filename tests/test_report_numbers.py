import csv
import json
import os

import numpy as np
import pytest

from scripts import report_numbers as RN

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HAVE = all(os.path.exists(os.path.join(ROOT, p)) for p in (RN.RQ1, RN.RQ2, RN.MC, RN.DUP, "MEASUREMENT_MACHINE.json"))
NAMES = {15: "bw", 37: "dia", 1480: "ilpd", 1464: "blood", 29: "ca", 31: "cg", 46938: "cust"}   # independent of RN
needs_data = pytest.mark.skipif(not HAVE, reason="campaign artifacts are not in this checkout")


@pytest.fixture(scope="module")
def built():
    cwd = os.getcwd(); os.chdir(ROOT)
    try:
        return RN.build(ROOT)["values"]
    finally:
        os.chdir(cwd)


@needs_data
def test_instability_recomputed_from_the_per_query_rows(built):
    rows = list(csv.DictReader(open(os.path.join(ROOT, RN.RQ1, "per_query.csv"))))
    checked = 0
    for did, short in NAMES.items():
        for cond, tag in (("size-0.25", "f025"), ("size-0.50", "f050"), ("size-0.80", "f080"),
                          ("ratio-0.50x", "r050"), ("ratio-0.25x", "r025")):     # independent of RN.SIZE
            v = [float(r["instability"]) for r in rows if int(r["dataset_id"]) == did and r["condition"] == cond]
            assert built[f"rq1_{short}_{tag}"]["value"] == pytest.approx(np.mean(v), rel=1e-9)
            checked += 1
    assert checked == 35


@needs_data
def test_a0_ratios_recomputed_from_the_raw_check(built):
    d = json.load(open(os.path.join(ROOT, RN.DUP)))
    for did, short in NAMES.items():
        v = d["datasets"][str(did)]; q = "phi" if v["exact"] else "prob"; st = v[q]["stats"]
        ref = st["other"]["median"]
        assert built[f"a0_{short}_dbl"]["value"] == pytest.approx(st["doubled"]["max"] / ref)
        assert built[f"a0_{short}_half"]["value"] == pytest.approx(st["half_doubled"]["median"] / ref)


@needs_data
def test_rq2_fidelity_recomputed_from_the_per_query_rows(built):
    rows = list(csv.DictReader(open(os.path.join(ROOT, RN.RQ2, "per_query.csv"))))
    for did, short in NAMES.items():
        for m, tag in (("V1", "a"), ("V2", "w"), ("LIME", "lime")):
            v = [float(r["fid_e"]) for r in rows if int(r["dataset_id"]) == did and r["method"] == m
                 and r["context"] == "size-0.50" and r["fid_e"] not in ("", "nan")]
            assert built[f"rq2_{short}_fid_{tag}"]["value"] == pytest.approx(np.mean(v), rel=1e-9)


@needs_data
def test_every_value_names_its_source(built):
    assert len(built) > 250 and all(v["source"] for v in built.values())


def test_a_key_written_twice_is_refused():
    b = RN.Book(); b.put("x", 1, "s")
    with pytest.raises(ValueError):
        b.put("x", 2, "s")


def test_a_missing_source_stops(tmp_path):
    with pytest.raises(RN.Missing):
        RN.environment(RN.Book(), str(tmp_path))


@needs_data
def test_cost_sums_the_chunk_seconds(built):
    import glob
    def seconds(sub, ids):
        return sum(json.load(open(f))["seconds"] for d in ids
                   for f in glob.glob(os.path.join(ROOT, "results", sub, str(d), "seed*", "*.done.json")))
    total = seconds("rq1_M10_nq30", (15, 37, 1480, 1464)) + seconds("rq1_M10_nq30_exact", (29, 31, 46938))
    assert built["cost_rq1_total_h"]["value"] == pytest.approx(total / 3600)
    assert built["cost_oddshap_h"]["value"] == pytest.approx(seconds("rq1_M10_nq30", (29, 31, 46938)) / 3600)
    bw = sum(json.load(open(f))["seconds"] for f in glob.glob(os.path.join(ROOT, "results", "rq1_M10_nq30", "15", "seed*", "*.done.json")))
    assert built["cost_rq1_bw_h"]["value"] == pytest.approx(bw / 3600)


def test_holm_by_hand():
    adj = RN.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert RN.holm({"a": 0.6, "b": 0.7}) == pytest.approx({"a": 1.0, "b": 1.0})


@needs_data
def test_seed_spread_matches_the_registered_cells(built):
    H = json.load(open(os.path.join(ROOT, RN.RQ1, "hypotheses.json")))
    for did, short in NAMES.items():
        cells = [v for k, v in H["H3"]["cells"].items() if k.startswith(f"{did}/")]
        if cells:
            assert built[f"ctrlsd_{short}_share"]["value"] == pytest.approx(np.std(cells, ddof=1))
            assert built[f"ctrl_{short}_share_min"]["value"] == pytest.approx(min(cells))
            assert built[f"ctrl_{short}_share_max"]["value"] == pytest.approx(max(cells))
    rows = list(csv.DictReader(open(os.path.join(ROOT, RN.RQ1, "per_query.csv"))))
    for did, short in NAMES.items():                       # instability sd recomputed independently
        per = {}
        for r in rows:
            if int(r["dataset_id"]) == did and r["condition"] == "size-0.25":
                per.setdefault(r["seed"], []).append(float(r["instability"]))
        assert len(per) == 3
        assert built[f"rq1sd_{short}_f025"]["value"] == pytest.approx(np.std([np.mean(v) for v in per.values()], ddof=1))


@needs_data
def test_kendall_and_no_fingerprint_keys(built):
    S = json.load(open(os.path.join(ROOT, RN.MC)))
    assert built["ck_bw_bound1"]["value"] == S["A5_kendall"]["datasets"]["15"]["1"]["bound_mean"]
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results-invariant/rq1_analysis/results_rq1_M10_nq30_nofp/summary.csv"))))
    dia = [float(r["instability_mean"]) for r in rows if r["dataset_id"] == "37" and r["condition"] == "size-0.25"]
    assert built["rq1nofp_dia_f025"]["value"] == pytest.approx(dia[0])
    assert {k for k in built if k.startswith("rq1nofp_")} == {f"rq1nofp_{d}_{t}" for d in ("dia", "blood")
                                                              for t in ("f025", "f050", "f080", "r050", "r025")}
    assert "l1_bw_alpha" in built and not any(k.endswith("_gamma") for k in built if k.startswith("l1_"))


@needs_data
def test_report_check_keys_recomputed_from_the_raw_files(built):
    d = json.load(open(os.path.join(ROOT, "results/duplication_check_s11_nofp.json")))
    assert d["fingerprint"] is False
    for did, short in NAMES.items():
        v = d["datasets"][str(did)]; q = "phi" if v["exact"] else "prob"; st = v[q]["stats"]
        assert built[f"a0nofp_{short}_dbl"]["value"] == pytest.approx(st["doubled"]["max"] / st["other"]["median"])
    sv = json.load(open(os.path.join(ROOT, "results/typing_survey.json")))
    cols = set()
    for x in sv["datasets"]["31"]["conditions"].values():
        cols |= set(x["columns"])
    assert built["survey_cg_columns"]["value"] == len(cols)
    assert built["env_lime"]["value"] == "0.2.0.1"


@needs_data
def test_decomposition_share_matches_the_analysis_summary(built):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results-invariant/rq1_analysis/results_rq1_M10_nq30_decomp/summary.csv"))))
    checked = 0
    for r in rows:
        short = NAMES[int(r["dataset_id"])]
        tag = {"size-0.25": "f025", "ratio-0.25x": "r025"}[r["condition"]]
        assert built[f"decomp_{short}_{tag}_share"]["value"] == pytest.approx(float(r["share_model_mean"]))
        checked += 1
    assert checked == 8


def test_lime_version_needs_the_pin_and_every_later_run_to_agree():
    assert RN.established_version("0.2.0.1", {"0.2.0.1"}) == "0.2.0.1"
    for later in ({"0.2.0.2"}, {"0.2.0.1", "unknown"}, set()):
        with pytest.raises(ValueError):
            RN.established_version("0.2.0.1", later)
    with pytest.raises(ValueError):
        RN.established_version(None, {"0.2.0.1"})


def test_survey_columns_take_the_union_over_conditions():
    v = {"conditions": {"a": {"columns": {"4": 3}}, "b": {"columns": {"5": 1, "4": 2}}, "c": {"columns": {}}}}
    assert RN.survey_columns(v) == [4, 5]


def test_revised_a0_rule_by_hand():
    rule = RN.a0_revised
    assert rule({"permuted": 0.0001, "doubled": 0.5722, "half_doubled": 0.0988}) == "not met"   # breast-w, seed 11
    assert rule({"permuted": 0.0001, "doubled": 0.01, "half_doubled": 0.3}) == "met"            # at the bound
    assert rule({"permuted": 0.0101, "doubled": 0.0, "half_doubled": 0.3}) == "not met"
    assert rule({"permuted": 0.0, "doubled": 0.005, "half_doubled": 0.05}) == "untested"
    assert rule({"permuted": 0.0, "doubled": 0.005, "half_doubled": 0.1}) == "met"
    assert rule({}) == "untested"


@needs_data
def test_revised_a0_keys_recomputed_from_the_raw_files(built):
    checked = 0
    for suffix, tag in (("", "a0rev"), ("_nofp", "a0revnofp")):
        for seed in (11, 22, 33):
            d = json.load(open(os.path.join(ROOT, f"results/duplication_check_s{seed}{suffix}.json")))
            fails = 0
            for did, short in NAMES.items():
                v = d["datasets"][str(did)]; r = v["phi" if v["exact"] else "prob"]["ratios"]
                bad = max(r["permuted"], r["doubled"]) > 0.01                 # independent of RN and the tool
                verdict = "not met" if bad else ("met" if r["half_doubled"] >= 0.1 else "untested")
                fails += bad
                if seed == 11:
                    assert built[f"{tag}_{short}_status"]["value"] == verdict
                checked += 1
            assert built[f"{tag}_s{seed}_count_fails"]["value"] == fails
    assert checked == 42


@needs_data
def test_decomposition_minimum_names_its_run(built):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "results-invariant/rq1_analysis/results_rq1_M10_nq30_decomp/per_query.csv"))))
    for cond, tag in (("size-0.25", "f025"), ("ratio-0.25x", "r025")):
        per = {}
        for r in rows:
            if r["condition"] == cond and r["share_model"] not in ("", "nan"):
                per.setdefault((int(r["dataset_id"]), int(r["seed"])), []).append(float(r["share_model"]))
        means = {k: np.mean(v) for k, v in per.items()}
        (did, seed), low = min(means.items(), key=lambda kv: kv[1])
        assert len(means) == 12 == built[f"decomp_{tag}_runs"]["value"]
        assert built[f"decomp_{tag}_min"]["value"] == pytest.approx(low)
        assert (built[f"decomp_{tag}_min_dataset"]["value"], built[f"decomp_{tag}_min_seed"]["value"]) == (NAMES[did], seed)


def _kendall_w(A):
    """Kendall's W with tie correction over the rows of |A|, written independently of src.metrics."""
    from scipy.stats import rankdata
    M, d = A.shape
    R = np.vstack([rankdata(np.abs(a)) for a in A])
    S = ((R.sum(0) - M * (d + 1) / 2) ** 2).sum()
    T = sum(((c := np.unique(r, return_counts=True)[1]) ** 3 - c).sum() for r in R)
    return 12 * S / (M * M * (d ** 3 - d) - M * T)


def test_kendall_w_helper_by_hand():
    assert _kendall_w(np.array([[3., 2, 1], [3, 2, 1]])) == pytest.approx(1.0)
    assert _kendall_w(np.array([[3., 2, 1], [1, 2, 3]])) == pytest.approx(0.0)


@needs_data
def test_per_seed_instability_recomputed_from_the_raw_explanations(built):
    for seed in (11, 22, 33):
        ex = {}
        for line in open(os.path.join(ROOT, f"results/rq1_M10_nq30_exact/29/seed{seed}/size-0.80.jsonl")):
            r = json.loads(line)
            if r["record"] == "explanation":
                ex.setdefault(r["query"], {})[r["m"]] = r["phi"]
        inst = [1 - _kendall_w(np.array([v[m] for m in sorted(v)])) for v in ex.values()]
        assert len(inst) == 30
        assert built[f"rq1seed_ca_f080_s{seed}"]["value"] == pytest.approx(np.mean(inst), rel=1e-9)


@needs_data
def test_qualitative_example_keys_recomputed_from_the_raw_explanations(built):
    ex = {}
    for line in open(os.path.join(ROOT, "results/rq1_M10_nq30/37/seed11/size-0.50.jsonl")):
        r = json.loads(line)
        if r["record"] == "explanation" and r["query"] == built["qe_query"]["value"]:
            ex[r["m"]] = np.abs(r["phi"])
    names = ["preg", "plas", "pres", "skin", "insu", "mass", "pedi", "age"]      # diabetes, OpenML 37
    sym = lambda x: "+" if x > 0 else ("-" if x < 0 else "0")
    for tag in ("cert", "unc"):
        i, j = names.index(built[f"qe_{tag}_feat_i"]["value"]), names.index(built[f"qe_{tag}_feat_j"]["value"])
        g = [ex[m][i] - ex[m][j] for m in range(10)]
        cal, test = g[:5], g[5:]
        k = sum(x * np.mean(cal) <= 0 for x in cal)
        assert built[f"qe_{tag}_K"]["value"] == k
        assert built[f"qe_{tag}_cal_signs"]["value"] == " ".join(sym(x) for x in cal)
        assert built[f"qe_{tag}_test_signs"]["value"] == " ".join(sym(x) for x in test)
        assert built[f"qe_{tag}_reversed"]["value"] == sum(np.sign(x) == -np.sign(np.mean(cal)) for x in test)
    assert built["qe_cert_K"]["value"] == 0 and built["qe_unc_K"]["value"] >= 3
    for tag in ("keep", "flip"):
        m = built[f"qe_{tag}_ctx"]["value"]
        order = sorted(range(8), key=lambda f: -ex[m][f])
        assert [built[f"qe_{tag}_rank_{names[f]}"]["value"] for f in order] == list(range(1, 9))
    i, j = names.index(built["qe_unc_feat_i"]["value"]), names.index(built["qe_unc_feat_j"]["value"])
    d = np.sign(np.mean([ex[m][i] - ex[m][j] for m in range(5)]))
    for tag, want in (("keep", d), ("flip", -d)):
        m = built[f"qe_{tag}_ctx"]["value"]
        assert m >= 5 and np.sign(ex[m][i] - ex[m][j]) == want
        assert built[f"qe_{tag}_phi_age"]["value"] != 0


def test_l1_positive_keys_recomputed_from_the_raw_files():
    """A0 counts from the raw ratios with the rule written out here; D keys from the raw chunks."""
    import glob as _g
    from src.rq1_analysis import read_chunk, chunk_rows
    b = RN.Book(); RN.l1_positive(b, ".")
    v = {k: x["value"] for k, x in b.values.items()}
    checked = 0
    for kind, short in (("nw", "nw"), ("logreg", "lr")):
        reg = {"invariant": 0, "NOT invariant": 0, "UNTESTED": 0}
        for path in _g.glob(f"results-invariant/l1_positive/a0_{kind}_s*.json"):
            for r in json.load(open(path))["datasets"].values():
                q = r["phi"]["ratios"]
                st = ("UNTESTED" if q["half_doubled"] < 0.1 else
                      "invariant" if max(q["permuted"], q["doubled"]) <= 0.01 else "NOT invariant")
                reg[st] += 1
        assert sum(reg.values()) == 21
        assert v[f"l1pos_{short}_a0reg_count_invariant"] == reg["invariant"]
        assert v[f"l1pos_{short}_a0reg_count_untested"] == reg["UNTESTED"]
        for did, ds in RN.DATASETS.items():
            per_seed = []
            for seed in (11, 22, 33):
                meta, recs = read_chunk(f"results-invariant/l1_positive/{kind}", did, seed, "size-0.50")
                per_seed.append(np.mean([r["kendall_distance"] for r in chunk_rows(meta, recs)]))
            assert abs(v[f"l1pos_{short}_{ds}_Df050"] - np.mean(per_seed)) < 1e-12
            assert abs(v[f"l1pos_{short}_{ds}_Df050_sd"] - np.std(per_seed, ddof=1)) < 1e-12
            checked += 1
    assert checked == 14


@needs_data
def test_reversal_and_shares_of_the_exact_rerun_recomputed_from_the_raw_explanations(built):
    """Certified pairs at the first level, their reversal rate and the share of excluded cells, on
    credit-approval, written from the definitions."""
    cells = cert = excl = 0; rev = 0.0
    for cond in ("size-0.25", "size-0.50", "size-0.80", "ratio-0.50x", "ratio-0.25x"):
        for seed in (11, 22, 33):
            ex = {}
            for line in open(os.path.join(ROOT, f"results/rq1_M10_nq30_exact/29/seed{seed}/{cond}.jsonl")):
                r = json.loads(line)
                if r["record"] == "explanation":
                    ex.setdefault(r["query"], {})[r["m"]] = np.abs(r["phi"])
            for v in ex.values():
                a = np.array([v[m] for m in range(10)])
                for i in range(a.shape[1]):
                    g = a[:, i, None] - a[:, i + 1:]
                    mean = g[:5].mean(axis=0); cells += g.shape[1]; excl += int((mean == 0).sum())
                    ok = (mean != 0) & (g[:5] * mean > 0).all(axis=0)
                    cert += int(ok.sum()); rev += float((g[5:, ok] * mean[ok] < 0).mean(axis=0).sum())
    assert built["cd_ca_excluded"]["value"] == excl and cells == 15 * 30 * 91
    assert built["cd_ca_share_0671"]["value"] == pytest.approx(cert / cells)
    assert built["cd_ca_rev_0671_pct"]["value"] == pytest.approx(100 * rev / cert)


@needs_data
def test_h5_and_e_stay_those_of_the_approximate_runs(built):
    assert [round(built[f"ctrl_{s}_e"]["value"], 2) for s in ("ca", "cg", "cust")] == [0.21, 0.47, 0.26]
    assert [round(built[f"ctrl_{s}_e_phi0"]["value"], 4) for s in ("ca", "cg", "cust")] == [0.0017, 0.0051, 0.0013]
    assert built["h3_cells"]["value"] == 12 and built["h3all_cells"]["value"] == 21
