"""The one-command round runner: its stop rules and its guard against pushing code."""
from __future__ import annotations
import importlib.util
import json
import subprocess
import sys

import pytest

from scripts.run_round import (ROUNDS, Stop, changed_paths, check_batch_independence,
                               status_paths, unexpected_changes)


def _write(tmp_path, **fields):
    p = tmp_path / "probe.json"
    p.write_text(json.dumps(fields))
    return str(p)


def test_batch_rule_passes_at_and_below_tolerance(tmp_path):
    assert "passed" in check_batch_independence(_write(tmp_path, batch_vs_single_maxdiff=0.0))
    assert "passed" in check_batch_independence(_write(tmp_path, batch_vs_single_maxdiff=1e-5))


@pytest.mark.parametrize("fields", [{"batch_vs_single_maxdiff": 2e-5},
                                    {"batch_vs_single_maxdiff": None},
                                    {}])
def test_batch_rule_stops(tmp_path, fields):
    with pytest.raises(Stop):
        check_batch_independence(_write(tmp_path, **fields))


def test_batch_rule_stops_when_the_file_is_missing(tmp_path):
    with pytest.raises(Stop):
        check_batch_independence(str(tmp_path / "absent.json"))


def test_only_result_directories_may_change():
    raw = "\0".join([" M results-probe/a.json", "?? results-probe/run_meta_x.json",
                      " M src/models.py", "?? results-probeX/sneaky.json",
                      "R  results-probe/new.json", "old.txt", ""])
    paths = changed_paths(raw)
    assert paths == ["results-probe/a.json", "results-probe/run_meta_x.json", "src/models.py",
                     "results-probeX/sneaky.json", "results-probe/new.json", "old.txt"]
    assert unexpected_changes(paths, ["results-probe"]) == ["src/models.py",
                                                             "results-probeX/sneaky.json", "old.txt"]
    assert unexpected_changes(changed_paths(""), ["results-probe"]) == []


def test_status_paths_on_a_real_repository(tmp_path, monkeypatch):
    """The first entry of `git status` starts with a space; its path must survive intact."""
    monkeypatch.chdir(tmp_path)
    run = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True)
    run("init", "-q"); run("config", "user.email", "t@t"); run("config", "user.name", "t")
    (tmp_path / "src").mkdir(); (tmp_path / "src" / "runs.py").write_text("a\n")
    (tmp_path / "xresults-probe").mkdir(); (tmp_path / "xresults-probe" / "f").write_text("a\n")
    run("add", "."); run("commit", "-q", "-m", "init")
    (tmp_path / "src" / "runs.py").write_text("b\n")
    (tmp_path / "xresults-probe" / "f").write_text("b\n")
    assert sorted(status_paths()) == ["src/runs.py", "xresults-probe/f"]
    assert sorted(unexpected_changes(status_paths(), ["results-probe"])) == ["src/runs.py",
                                                                           "xresults-probe/f"]


def test_every_round_command_is_an_existing_module():
    for name, spec in ROUNDS.items():
        for cmd in spec["commands"]:
            assert cmd[0] == "-m", name
            assert importlib.util.find_spec(cmd[1]) is not None, (name, cmd[1])


def test_dry_run_prints_the_plan_and_runs_nothing():
    out = subprocess.run([sys.executable, "-m", "scripts.run_round", "m1-probes", "--dry-run"],
                         capture_output=True, text=True, check=True).stdout
    assert "pip install -q -r requirements.txt" in out
    assert "scripts.timing_probe --n 500 --d 9 --k 30" in out
    assert "commit results-probe and push" in out
