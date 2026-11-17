"""The description of the measurement machine: what it reads, and its guard against replacing
the description of another machine. The Windows branch (registry, GlobalMemoryStatusEx,
PowerShell) cannot run on the development machine; its failures are listed under "errors"."""
from __future__ import annotations
import json

import pytest

import tools.machine_info as MI


def test_nvidia_smi_rows():
    text = "NVIDIA GeForce RTX 5060 Ti, 581.15, 16311\nTesla T4, 550.54.15, 15360\n"
    assert MI.parse_nvidia_smi(text) == [
        {"name": "NVIDIA GeForce RTX 5060 Ti", "driver": "581.15", "memory_gb": 15.9},
        {"name": "Tesla T4", "driver": "550.54.15", "memory_gb": 15.0}]
    assert MI.parse_nvidia_smi("") == [] and MI.parse_nvidia_smi("garbage line\n") == []


def test_proc_cpuinfo_counts_physical_cores_not_threads():
    block = "processor\t: {p}\nmodel name\t: AMD Ryzen 9 9950X\nphysical id\t: 0\ncore id\t\t: {c}\n\n"
    text = "".join(block.format(p=p, c=p % 16) for p in range(32))           # 16 cores, 32 threads
    assert MI.parse_proc_cpuinfo(text) == ("AMD Ryzen 9 9950X", 16)
    assert MI.parse_proc_cpuinfo("model name\t: X\n") == ("X", None)        # no core ids: unknown, not 0


def test_meminfo_in_gib():
    assert MI.parse_meminfo("MemTotal:       65536000 kB\nMemFree: 1 kB\n") == 62.5
    assert MI.parse_meminfo("MemFree: 1 kB\n") is None


def test_describe_has_every_field_and_lists_what_it_could_not_read():
    d = MI.describe()
    for key in ("utc", "hostname", "os", "architecture", "cpu", "cpu_physical_cores", "cpu_logical_threads",
                "ram_gb", "gpus", "locked", "errors"):
        assert key in d
    assert set(d["locked"]) == set(MI.LOCKED)
    if d["locked"]["nvidia_driver"] is None:
        assert any(e.startswith("nvidia-smi") for e in d["errors"])          # absence is said, not hidden
    json.dumps(d).encode("ascii")                                             # the file stays ASCII


def _desc(host="pc", gpu="NVIDIA GeForce RTX 5060 Ti", torch="2.14.0+cu130"):
    return {"hostname": host, "locked": {"gpu": gpu, "torch": torch, "cuda": "13.0", "python": "3.13.7",
                                         "nvidia_driver": "581.15"}}


def test_write_refuses_to_replace_another_machine(tmp_path):
    p = tmp_path / "MEASUREMENT_MACHINE.json"
    MI.write(_desc(), p)
    MI.write(_desc(), p)                                                      # the same machine again: fine
    for other in (_desc(host="colab"), _desc(gpu="Tesla T4"), _desc(torch="2.11.0+cu130")):
        with pytest.raises(SystemExit, match="describes another machine or environment"):
            MI.write(other, p)
    MI.write(_desc(host="colab"), p, replace=True)
    assert json.loads(p.read_text())["hostname"] == "colab"


def test_config_lock_matches_the_recorded_measurement_machine():
    """config.MEASUREMENT_ENV must be exactly the 'locked' block of MEASUREMENT_MACHINE.json."""
    import json
    import config
    from tools import machine_info
    recorded = json.loads(machine_info.OUT.read_text())
    assert set(config.MEASUREMENT_ENV) == set(machine_info.LOCKED)
    assert config.MEASUREMENT_ENV == {k: recorded["locked"][k] for k in machine_info.LOCKED}
