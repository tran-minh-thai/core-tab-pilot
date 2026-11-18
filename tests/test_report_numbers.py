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
    total = sum(json.load(open(f))["seconds"] for f in glob.glob(os.path.join(ROOT, "results", "rq1_M10_nq30", "*", "seed*", "*.done.json")))
    assert built["cost_rq1_total_h"]["value"] == pytest.approx(total / 3600)
    bw = sum(json.load(open(f))["seconds"] for f in glob.glob(os.path.join(ROOT, "results", "rq1_M10_nq30", "15", "seed*", "*.done.json")))
    assert built["cost_rq1_bw_h"]["value"] == pytest.approx(bw / 3600)
