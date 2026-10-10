"""The RQ1 command reserves COMPLETE for the full plan (the round runner skips a completed round)."""
from __future__ import annotations
import re

import pytest

import config as C
from scripts.run_rq1 import completion_marker

ALL = list(C.RQ1_SEEDS)


@pytest.mark.parametrize("datasets, seeds, conditions, marker, expected", [
    (None, ALL, None, None, "COMPLETE"),
    ([37], ALL, None, None, None),
    (None, ALL[:1], None, None, None),
    (None, ALL, ["size-0.50"], None, None),
    ([37, 1464], ALL[:1], None, "SIGNAL", "SIGNAL"),
    (None, ALL, None, "COMPLETE", "COMPLETE"),
])
def test_completion_marker(datasets, seeds, conditions, marker, expected):
    assert completion_marker(datasets, seeds, conditions, marker) == expected


def test_a_partial_plan_cannot_claim_complete():
    with pytest.raises(SystemExit, match="reserved for the full plan"):
        completion_marker([37], ALL, None, "COMPLETE")


def test_bootstrap_only_on_the_configured_datasets():
    from scripts.run_rq1 import build_plan
    listed = C.RQ1_BOOTSTRAP_DATASETS[0]
    plan = build_plan([{"id": listed, "d": 4}, {"id": 999999, "d": 4}, {"id": 888888, "d": 20}], [11])
    names = {(did, c.name) for did, _, c in plan}
    assert (listed, "bootstrap-1.00") in names
    assert not any(n == "bootstrap-1.00" for did, n in names if did != listed)
    assert (888888, "explainer") in names and (999999, "explainer") not in names   # d > exact limit


def test_config_matches_the_chosen_cost_option():
    assert C.RQ1_EXACT_MAX_D == 10 and C.RQ1_CROSS_TERMS == "reference"
    assert set(C.RQ1_BOOTSTRAP_DATASETS) == {37, 1464}


@pytest.mark.parametrize("model, probe, base", [("tabpfn", False, C.RQ1_RESULTS_DIR), ("tabpfn", True, C.RESULTS_DIR),
                                               ("sklearn", False, C.RESULTS_DIR), ("sklearn", True, C.RESULTS_DIR)])
def test_only_the_tabpfn_campaign_writes_to_the_reportable_tree(model, probe, base):
    import os
    from scripts.run_rq1 import root_dir
    from pathlib import Path
    root = root_dir(10, 30, model, probe)
    assert Path(root).parts[0] == base and root.endswith("rq1_M10_nq30" + ("" if model == "tabpfn" else "_sklearn"))


PC_GPU = "NVIDIA GeForce RTX 5060 Ti"                   # a declared name, for the tests only


@pytest.mark.parametrize("gpu, ok", [(PC_GPU, True), ("Tesla T4", False), ("NVIDIA A100-SXM4-40GB", False),
                                     ("NVIDIA L4", False), ("", False)])
def test_measurement_gpu_check(gpu, ok, monkeypatch):
    from scripts.run_rq1 import check_measurement_gpu
    monkeypatch.setattr(C, "MEASUREMENT_ENV", {"gpu": PC_GPU})
    if ok:
        check_measurement_gpu(gpu)
    else:
        with pytest.raises(SystemExit, match=f"measurement GPU '{PC_GPU}'"):
            check_measurement_gpu(gpu)


@pytest.mark.parametrize("gpu", [PC_GPU, "Tesla T4", ""])
def test_no_gpu_passes_while_none_is_declared(gpu, monkeypatch):
    from scripts.run_rq1 import check_measurement_gpu
    monkeypatch.setattr(C, "MEASUREMENT_ENV", {})
    with pytest.raises(SystemExit, match="no measurement machine is declared yet"):
        check_measurement_gpu(gpu)



LOCKED = {"gpu": PC_GPU, "torch": "2.14.0+cu130", "cuda": "13.0", "python": "3.13.7", "nvidia_driver": "581.15"}


def test_the_locked_environment_passes_only_when_every_field_matches(monkeypatch):
    from scripts.run_rq1 import check_measurement_gpu
    monkeypatch.setattr(C, "MEASUREMENT_ENV", dict(LOCKED))
    here = {k: v for k, v in LOCKED.items() if k != "gpu"}
    check_measurement_gpu(PC_GPU, env=here)
    for key, other in [("torch", "2.11.0+cu130"), ("cuda", "12.8"), ("python", "3.13.8"), ("nvidia_driver", "590.1"),
                       ("torch", None)]:
        with pytest.raises(SystemExit, match=re.escape(f"{key} is {other!r} here, locked {LOCKED[key]!r}")):
            check_measurement_gpu(PC_GPU, env={**here, key: other})


def test_the_environment_is_read_from_the_machine_when_not_given(monkeypatch):
    import tools.machine_info as MI
    from scripts.run_rq1 import check_measurement_gpu
    monkeypatch.setattr(C, "MEASUREMENT_ENV", dict(LOCKED))
    monkeypatch.setattr(MI, "current_env", lambda errors=None: {**LOCKED, "torch": "2.11.0+cu130"})
    with pytest.raises(SystemExit, match="torch is '2.11.0\\+cu130' here"):
        check_measurement_gpu(PC_GPU)


@pytest.mark.parametrize("argv, declared, gpu, expect_stop, reportable", [
    ([], PC_GPU, "", True, True), ([], PC_GPU, "NVIDIA L4", True, True), ([], PC_GPU, "Tesla T4", True, True),
    ([], PC_GPU, PC_GPU, False, True), ([], "", PC_GPU, True, True),
    (["--probe"], "", "", False, False), (["--model", "sklearn"], "", "", False, False)])
def test_main_checks_the_gpu_before_writing_to_the_reportable_tree(tmp_path, monkeypatch, argv, declared, gpu,
                                                                     expect_stop, reportable):
    import scripts.run_rq1 as RQ
    monkeypatch.setattr(C, "MEASUREMENT_ENV", {"gpu": declared} if declared else {})
    monkeypatch.setattr(C, "RQ1_RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(C, "RESULTS_DIR", str(tmp_path / "results-probe"))
    monkeypatch.setattr(RQ, "current_gpu", lambda: gpu)
    seen = {}

    def fake_run_plan(plan, *a, **kw):
        seen.update(kw)
        return {"planned": len(plan), "already_done": 0, "ran": len(plan), "remaining": 0}
    monkeypatch.setattr(RQ.R, "run_plan", fake_run_plan)
    monkeypatch.setattr(RQ, "write_complete", lambda *a, **k: None)
    args = ["--datasets", "37", "--seeds", "11"] + argv
    if expect_stop:
        with pytest.raises(SystemExit, match="measurement GPU"):
            RQ.main(args)
        assert not seen and not (tmp_path / "results").exists()            # nothing written
    else:
        RQ.main(args)
        assert seen["record_seconds"] == reportable
        assert (tmp_path / ("results" if reportable else "results-probe")).exists()


def test_a_run_without_the_fingerprint_has_its_own_root():
    from scripts.run_rq1 import root_dir
    assert root_dir(10, 30, "tabpfn").endswith("rq1_M10_nq30")
    assert root_dir(10, 30, "tabpfn", fingerprint=False).endswith("rq1_M10_nq30_nofp")
    assert root_dir(10, 30, "tabpfn", probe=True, fingerprint=False).endswith("rq1_M10_nq30_nofp")
