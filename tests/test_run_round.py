"""The one-command round runner: its stop rules and its guard against pushing code."""
from __future__ import annotations
import importlib.util
import json
import subprocess
import sys

import pytest

import config as C
import scripts.resampling_check as RC
from scripts.run_round import (ROUNDS, Stop, changed_paths, check_batch_independence,
                               pushed_in, status_paths, unexpected_changes)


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


def test_dry_run_lists_several_rounds_in_order():
    out = subprocess.run([sys.executable, "-m", "scripts.run_round", "m1-probes",
                          "m1-resampling-check", "--dry-run"],
                         capture_output=True, text=True, check=True).stdout
    assert out.index("round m1-probes:") < out.index("round m1-resampling-check:")
    assert "-m scripts.resampling_check" in out and out.count("then commit results-probe and push") == 2


def test_round_manifests_are_where_their_commands_write():
    """A round is recognised as pushed by its manifest path; a stale path would rerun it forever."""
    for name, spec in ROUNDS.items():
        assert spec["results"] == [C.RESULTS_DIR], name
        assert spec["manifest"].startswith(C.RESULTS_DIR + "/run_meta_"), name
    label = f"resampling_check_M{RC.M_CONTEXTS}_nq{RC.N_QUERIES}_s{len(RC.SEEDS)}"
    assert ROUNDS["m1-resampling-check"]["manifest"] == f"{C.RESULTS_DIR}/run_meta_{label}.json"
    assert ROUNDS["m1-probes"]["manifest"] == \
        f"{C.RESULTS_DIR}/run_meta_timing_probe_{C.SHAP_REMOVAL}_n500_d9.json"


def test_pushed_in_reads_the_upstream_branch(tmp_path, monkeypatch):
    run = lambda *a, cwd: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)
    remote, clone = tmp_path / "remote.git", tmp_path / "clone"
    run("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    run("clone", "-q", str(remote), str(clone), cwd=tmp_path)
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        run("config", k, v, cwd=clone)
    (clone / "r").mkdir(); (clone / "r" / "a.json").write_text("{}")
    run("add", ".", cwd=clone); run("commit", "-q", "-m", "a", cwd=clone)
    run("push", "-q", "-u", "origin", "main", cwd=clone)
    monkeypatch.chdir(clone)
    assert pushed_in("r/a.json")                               # pushed
    (clone / "r" / "b.json").write_text("{}")
    assert pushed_in("r/b.json") is None                       # untracked
    run("add", ".", cwd=clone); run("commit", "-q", "-m", "b", cwd=clone)
    assert pushed_in("r/b.json") is None                       # committed but not pushed
    run("push", "-q", cwd=clone)
    assert pushed_in("r/b.json")
    assert pushed_in("r/missing.json") is None


def test_main_skips_pushed_rounds_unless_rerun(tmp_path, monkeypatch, capsys):
    import scripts.run_round as RR
    run = lambda *a, cwd: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)
    remote, clone = tmp_path / "remote.git", tmp_path / "clone"
    run("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    run("clone", "-q", str(remote), str(clone), cwd=tmp_path)
    for k, v in (("user.email", "t@t"), ("user.name", "t")):
        run("config", k, v, cwd=clone)
    manifest = clone / ROUNDS["m1-probes"]["manifest"]
    manifest.parent.mkdir(parents=True); manifest.write_text("{}")
    run("add", ".", cwd=clone); run("commit", "-q", "-m", "results", cwd=clone)
    run("push", "-q", "-u", "origin", "main", cwd=clone)
    monkeypatch.chdir(clone)

    def reached(cmd, **kw):
        raise RR.Stop("reached setup")
    monkeypatch.setattr(RR, "run", reached)
    assert RR.main(["m1-probes"]) == 0
    assert "DONE: m1-probes SKIPPED (already pushed in" in capsys.readouterr().out
    assert RR.main(["m1-probes", "--rerun"]) == 2
    assert "STOP: reached setup" in capsys.readouterr().out
    assert RR.main(["m1-probes", "m1-resampling-check"]) == 2      # the second is not pushed yet
    out = capsys.readouterr().out
    assert "Finished before the stop: m1-probes SKIPPED" in out and "STOP: reached setup" in out
