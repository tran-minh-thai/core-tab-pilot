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
                          "m2-duplication-check", "--dry-run"],
                         capture_output=True, text=True, check=True).stdout
    assert out.index("round m1-probes:") < out.index("round m2-duplication-check:")
    assert "-m scripts.duplication_check" in out and out.count("then commit results-probe and push") == 2


def test_round_manifests_are_where_their_commands_write():
    """A round is recognised as pushed by its manifest path; a stale path would rerun it forever."""
    from pathlib import Path
    from scripts.run_rq1 import root_dir
    for name, spec in ROUNDS.items():
        if "done_file" in spec:                           # a round run in several goes (RQ1, RQ2)
            from scripts.run_rq2 import root_dir as rq2_root_dir
            runs = [c for c in spec["commands"] if "scripts.run_rq1" in c or "scripts.run_rq2" in c]
            assert len(runs) == 1, name
            cmd = runs[0]
            marker = cmd[cmd.index("--marker") + 1] if "--marker" in cmd else "COMPLETE"
            tag = cmd[cmd.index("--root-tag") + 1] if "--root-tag" in cmd else ""
            root = (root_dir(C.RQ1_M, C.RQ1_N_QUERIES, "tabpfn", probe="--probe" in cmd,
                             fingerprint="--no-fingerprint" not in cmd, tag=tag) if "scripts.run_rq1" in cmd
                    else rq2_root_dir(C.RQ2_N_QUERIES, "tabpfn", probe="--probe" in cmd))
            assert Path(spec["done_file"]) == Path(root) / f"{marker}.json", name
            assert "--m" not in cmd and "--n-queries" not in cmd and "--model" not in cmd, name
            # every directory the round writes into is committed: the RQ1 root, plus the probe
            # tree when another command (the typing check) writes there
            expected = {Path(root).parts[0]} | ({C.RESULTS_DIR} if len(spec["commands"]) > 1 else set())
            assert set(spec["results"]) == expected, name
        else:
            reportable = any("--reportable" in c or ("scripts.resampling_check" in c and "--probe" not in c)
                             for c in spec["commands"])
            tree = C.RQ1_RESULTS_DIR if reportable else C.RESULTS_DIR
            assert spec["results"] == [tree], name
            assert spec["manifest"].startswith(tree + "/run_meta_"), name
    assert ROUNDS["m2-rq1"]["results"] == [C.RQ1_RESULTS_DIR]                  # the campaign is reportable
    assert ROUNDS["m3-rq2"]["results"] == [C.RQ2_RESULTS_DIR] and "--probe" in ROUNDS["m3-rq2-signal"]["commands"][0]
    assert ROUNDS["m2-duplication-check"]["manifest"] == f"{C.RESULTS_DIR}/run_meta_duplication_check.json"
    assert "--probe" in ROUNDS["m2-rq1-signal"]["commands"][1]                 # the signal round is not
    assert "m1-resampling-check" not in ROUNDS                                # replaced, its results kept
    assert ROUNDS["m2-resampling-check"]["manifest"] == f"{C.RQ1_RESULTS_DIR}/run_meta_{RC.out_label()}.json"
    from scripts.run_round import BATCH_FILE
    from scripts.timing_probe import probe_tag
    first = ROUNDS["m1-probes"]["commands"][0]
    assert first[first.index("--n") + 1] == "500" and first[first.index("--d") + 1] == "9"
    assert "--precision" not in first and "--shap-removal" not in first      # config defaults
    tag = probe_tag(C.SHAP_REMOVAL, C.TABPFN_INFERENCE_PRECISION, 500, 9)
    assert ROUNDS["m1-probes"]["manifest"] == f"{C.RESULTS_DIR}/run_meta_timing_probe_{tag}.json"
    assert BATCH_FILE == f"{C.RESULTS_DIR}/timing_probe_{tag}.json"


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
    assert RR.main(["m1-probes", "m2-duplication-check"]) == 2     # the second is not pushed yet
    out = capsys.readouterr().out
    assert "Finished before the stop: m1-probes SKIPPED" in out and "STOP: reached setup" in out


def _two_clones(tmp_path):
    run = lambda *a, cwd: subprocess.run(["git", *a], cwd=cwd, check=True, capture_output=True)
    remote = tmp_path / "remote.git"
    run("init", "-q", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    clones = []
    for name in ("runner", "developer"):
        c = tmp_path / name
        run("clone", "-q", str(remote), str(c), cwd=tmp_path)
        for k, v in (("user.email", "t@t"), ("user.name", name)):
            run("config", k, v, cwd=c)
        clones.append(c)
    runner, dev = clones
    (runner / "src").mkdir(); (runner / "src" / "code.py").write_bytes(b"A = 1\n")   # bytes: no CRLF on Windows
    run("add", ".", cwd=runner); run("commit", "-q", "-m", "code", cwd=runner)
    run("push", "-q", "-u", "origin", "main", cwd=runner)
    run("pull", "-q", "origin", "main", cwd=dev)
    return run, runner, dev


def _fake_rounds(monkeypatch, RR):
    write = ("import json, os; os.makedirs('results-probe', exist_ok=True); "
             "json.dump({{'code': {{'code_sha256': 'x'}}}}, open('results-probe/run_meta_{0}.json', 'w'))")
    monkeypatch.setattr(RR, "ROUNDS", {
        n: {"commands": [["-c", write.format(n)]], "stops": {}, "results": ["results-probe"],
            "manifest": f"results-probe/run_meta_{n}.json"} for n in ("r1", "r2")})
    real_run = RR.run
    monkeypatch.setattr(RR, "run", lambda cmd, **kw: None if ("pip" in cmd or "pytest" in cmd)
                        else real_run(cmd, **kw))
    monkeypatch.setattr(RR, "gpu_name", lambda: "fake GPU")
    monkeypatch.setattr(RR, "github_login", lambda: None)


@pytest.mark.parametrize("pushed_meanwhile, expect_stop", [("src/code.py", True),
                                                           ("results-probe/other.json", False)])
def test_no_round_runs_on_code_that_arrived_during_the_run(tmp_path, monkeypatch, capsys,
                                                           pushed_meanwhile, expect_stop):
    """Code pushed by someone else while a multi-round command runs reaches the runner through
    the rebase that follows a rejected push; the next round must not run on it."""
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    f = dev / pushed_meanwhile
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text("changed = True\n")
    run("add", ".", cwd=dev); run("commit", "-q", "-m", "meanwhile", cwd=dev); run("push", "-q", cwd=dev)
    _fake_rounds(monkeypatch, RR)
    monkeypatch.chdir(runner)
    code = RR.main(["r1", "r2"])
    out = capsys.readouterr().out
    assert "PUSHED r1" in out                                  # r1 was pushed through the rebase
    if expect_stop:
        assert code == 2 and "code on the branch changed during this run (src/code.py)" in out
        assert "Finished before the stop: r1 PUSHED" in out and "PUSHED r2" not in out
    else:
        assert code == 0 and "PUSHED r2" in out



@pytest.mark.parametrize("push", [True, False])
def test_a_stopped_round_saves_its_files_and_keeps_published_ones(tmp_path, monkeypatch, capsys, push):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    (runner / "results-probe").mkdir()
    (runner / "results-probe" / "old.json").write_text("published\n")
    run("add", ".", cwd=runner); run("commit", "-q", "-m", "published", cwd=runner)
    run("push", "-q", cwd=runner)
    # like a fresh Colab clone: no committer identity until the runner sets one
    for key in ("user.name", "user.email"):
        run("config", "--unset", key, cwd=runner)
    run("config", "user.useConfigOnly", "true", cwd=runner)
    empty = tmp_path / "empty.gitconfig"; empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty)); monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    _fake_rounds(monkeypatch, RR)
    write = ("import json, os; os.makedirs('results-probe/sub', exist_ok=True); "
             "open('results-probe/new.json', 'w').write('new'); "
             "open('results-probe/sub/deep.json', 'w').write('deep'); "
             "open('results-probe/old.json', 'w').write('overwritten'); "
             "json.dump({'code': {'code_sha256': 'x'}}, open('results-probe/run_meta_r1.json', 'w'))")
    RR.ROUNDS["r1"]["commands"] = [["-c", write]]
    RR.ROUNDS["r1"]["stops"] = {0: ["always_stop"]}
    monkeypatch.setitem(RR.CHECKS, "always_stop", lambda: (_ for _ in ()).throw(RR.Stop("rule fired")))
    monkeypatch.chdir(runner)
    code = RR.main(["r1", "r2"] + ([] if push else ["--no-push"]))
    out = capsys.readouterr().out
    assert code == 2 and "STOP: rule fired" in out and "===== round r2" not in out
    assert "SAVED the files of the stopped round" in out
    saved = [p for p in (runner / "results-probe" / "stopped").iterdir()]
    assert len(saved) == 1 and saved[0].name.startswith("r1-")
    names = sorted(p.relative_to(saved[0]).as_posix() for p in saved[0].rglob("*") if p.is_file())
    assert names == ["STOP.txt", "new.json", "old.json", "run_meta_r1.json", "sub/deep.json"]
    assert (saved[0] / "old.json").read_text() == "overwritten"
    assert "rule fired" in (saved[0] / "STOP.txt").read_text()
    assert (runner / "results-probe" / "old.json").read_text() == "published\n"   # restored
    assert not (runner / "results-probe" / "run_meta_r1.json").exists()
    assert RR.pushed_in("results-probe/run_meta_r1.json") is None                   # not taken as done
    tracked = subprocess.run(["git", "ls-files", "--", "results-probe"], cwd=runner,
                             capture_output=True, text=True).stdout.split()
    in_upstream = subprocess.run(["git", "ls-tree", "-r", "--name-only", "@{u}", "--", "results-probe"],
                                 cwd=runner, capture_output=True, text=True).stdout.split()
    if push:
        assert any(p.endswith("/STOP.txt") for p in in_upstream) and "results-probe/old.json" in in_upstream
    else:
        assert not any("/stopped/" in p for p in tracked + in_upstream)


def test_a_stop_before_any_round_saves_nothing(tmp_path, monkeypatch, capsys):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    _fake_rounds(monkeypatch, RR)
    monkeypatch.setattr(RR, "gpu_name", lambda: "")
    monkeypatch.chdir(runner)
    assert RR.main(["r1"]) == 2
    out = capsys.readouterr().out
    assert "no CUDA GPU" in out and "SAVED" not in out and not (runner / "results-probe").exists()



def _resumable_round(monkeypatch, RR, finish_after: int):
    """One round that needs `finish_after` runs: each run adds a piece; the last writes DONE.json."""
    code = ("import json, os, glob; os.makedirs('results-probe/rq', exist_ok=True); "
            "n = len(glob.glob('results-probe/rq/piece*.json')); "
            "open(f'results-probe/rq/piece{n}.json', 'w').write('{}'); "
            f"n + 1 >= {finish_after} and open('results-probe/rq/DONE.json', 'w').write('{{}}')")
    monkeypatch.setattr(RR, "ROUNDS", {"rr": {"commands": [["-c", code]], "stops": {},
                                              "results": ["results-probe"],
                                              "done_file": "results-probe/rq/DONE.json"}})
    real_run = RR.run
    monkeypatch.setattr(RR, "run", lambda cmd, **kw: None if ("pip" in cmd or "pytest" in cmd)
                        else real_run(cmd, **kw))
    monkeypatch.setattr(RR, "gpu_name", lambda: "fake GPU")
    monkeypatch.setattr(RR, "github_login", lambda: None)


def test_a_round_run_in_several_goes_continues_until_its_done_file(tmp_path, monkeypatch, capsys):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    _resumable_round(monkeypatch, RR, finish_after=2)
    monkeypatch.chdir(runner)
    assert RR.main(["rr"]) == 0
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out.startswith("CONTINUE: rr PUSHED") and "NOT FINISHED" in out
    assert RR.main(["rr"]) == 0                                   # not skipped: runs again
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out.startswith("DONE: rr PUSHED") and "NOT FINISHED" not in out
    assert RR.main(["rr"]) == 0
    assert "rr SKIPPED" in capsys.readouterr().out                # finished: skipped from now on
    pieces = subprocess.run(["git", "ls-tree", "-r", "--name-only", "@{u}", "results-probe/rq"], cwd=runner,
                            capture_output=True, text=True).stdout.split()
    assert pieces == ["results-probe/rq/DONE.json", "results-probe/rq/piece0.json", "results-probe/rq/piece1.json"]


def test_a_stopped_round_run_in_several_goes_keeps_its_pieces_in_place(tmp_path, monkeypatch, capsys):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    _resumable_round(monkeypatch, RR, finish_after=5)
    crash = ("import os; os.makedirs('results-probe/rq', exist_ok=True); "
             "open('results-probe/rq/piece0.json', 'w').write('{}'); "
             "open('results-probe/rq/piece1.json.partial', 'w').write('half'); raise SystemExit(1)")
    RR.ROUNDS["rr"]["commands"] = [["-c", crash]]
    monkeypatch.chdir(runner)
    assert RR.main(["rr"]) == 3
    out = capsys.readouterr().out
    assert "SAVED the progress of the stopped round in place" in out
    upstream = subprocess.run(["git", "ls-tree", "-r", "--name-only", "@{u}", "results-probe"], cwd=runner,
                              capture_output=True, text=True).stdout.split()
    assert "results-probe/rq/piece0.json" in upstream                       # kept where it was
    assert not any(p.endswith(".partial") for p in upstream)               # unfinished file dropped
    assert any(p.endswith("/STOP.txt") and "/stopped/rr-" in p for p in upstream)
    assert RR.pushed_in("results-probe/rq/DONE.json") is None              # the round is not done


def _upstream_commits(runner, text):
    log = subprocess.run(["git", "log", "--format=%s", "@{u}"], cwd=runner, capture_output=True, text=True).stdout
    return [l for l in log.splitlines() if text in l]


def test_a_repeating_round_pushes_every_go_until_done(tmp_path, monkeypatch, capsys):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    _resumable_round(monkeypatch, RR, finish_after=3)
    RR.ROUNDS["rr"]["repeat_minutes"] = 60
    monkeypatch.chdir(runner)
    assert RR.main(["rr"]) == 0
    out = capsys.readouterr().out
    assert out.strip().splitlines()[-1].startswith("DONE: rr PUSHED") and "(go 3)" in out and "(go 4)" not in out
    pushes = _upstream_commits(runner, "Add results of round rr")
    assert len(pushes) == 3 and sum("(partial)" in p for p in pushes) == 2        # each go pushed


def test_a_repeating_round_stops_at_its_time_budget(tmp_path, monkeypatch, capsys):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    _resumable_round(monkeypatch, RR, finish_after=3)
    RR.ROUNDS["rr"]["repeat_minutes"] = 1e-9               # positive (0 would mean "no repeat"), spent at once
    monkeypatch.chdir(runner)
    assert RR.main(["rr"]) == 0
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert out.startswith("CONTINUE: rr PUSHED") and "NOT FINISHED" in out
    assert len(_upstream_commits(runner, "Add results of round rr")) == 1


def test_a_go_without_any_new_result_stops(tmp_path, monkeypatch, capsys):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    _resumable_round(monkeypatch, RR, finish_after=3)
    RR.ROUNDS["rr"]["commands"] = [["-c", "pass"]]
    RR.ROUNDS["rr"]["repeat_minutes"] = 60
    monkeypatch.chdir(runner)
    assert RR.main(["rr"]) == 2
    assert "added no result in go 1" in capsys.readouterr().out


def test_the_campaign_rounds_push_every_thirty_minutes():
    for name in ("m2-rq1", "m3-rq2"):
        cmd = ROUNDS[name]["commands"][0]
        assert cmd[cmd.index("--max-minutes") + 1] == "30" and ROUNDS[name]["repeat_minutes"] == 600, name
    assert ROUNDS["m2-duplication-check-nofp"]["manifest"] == f"{C.RESULTS_DIR}/run_meta_duplication_check_nofp.json"
    assert ROUNDS["m2-duplication-check-nofp"]["commands"][1][-1] == "--no-fingerprint"


def test_the_ablation_and_evidence_rounds():
    from scripts.duplication_check import out_label
    import scripts.resampling_check as RC2
    ev = ROUNDS["m2-evidence"]
    assert [c[c.index("--seed") + 1] for c in ev["commands"]] == [str(s) for s in C.RQ1_SEEDS]
    assert ev["manifest"] == f"{C.RQ1_RESULTS_DIR}/run_meta_{out_label(C.RQ1_SEEDS[-1], reportable=True)}.json"
    ab = ROUNDS["m2-rq1-nofp"]["commands"][0]
    assert "--no-fingerprint" in ab and ab[ab.index("--marker") + 1] == "ABLATION"
    assert ROUNDS["m2-resampling-check-nofp"]["manifest"] == \
        f"{C.RQ1_RESULTS_DIR}/run_meta_{RC2.out_label(fingerprint=False)}.json"


class _FakeKernel:
    """Stands in for ctypes.windll.kernel32: records each SetThreadExecutionState call."""

    def __init__(self, result=1):
        self.calls, self.result = [], result

    def SetThreadExecutionState(self, flags):
        self.calls.append(flags)
        return self.result


def test_keep_awake_holds_the_system_and_releases_it():
    import scripts.run_round as RR
    k = _FakeKernel()
    with RR.keep_awake(k) as awake:
        assert awake and k.calls == [RR.ES_CONTINUOUS | RR.ES_SYSTEM_REQUIRED]
    assert k.calls == [RR.ES_CONTINUOUS | RR.ES_SYSTEM_REQUIRED, RR.ES_CONTINUOUS]
    assert (RR.ES_CONTINUOUS, RR.ES_SYSTEM_REQUIRED) == (0x80000000, 0x00000001)   # the documented values


def test_keep_awake_stops_when_windows_refuses():
    import scripts.run_round as RR
    with pytest.raises(Stop, match="could not keep this Windows machine awake"):
        with RR.keep_awake(_FakeKernel(result=0)):
            pass


def test_keep_awake_does_nothing_off_windows(monkeypatch):
    import scripts.run_round as RR
    monkeypatch.setattr(RR.sys, "platform", "darwin")
    with RR.keep_awake() as awake:
        assert awake is False


@pytest.mark.parametrize("result", [1, 0])
def test_main_releases_the_machine_on_every_way_out(tmp_path, monkeypatch, capsys, result):
    import scripts.run_round as RR
    run, runner, dev = _two_clones(tmp_path)
    _fake_rounds(monkeypatch, RR)
    monkeypatch.setattr(RR, "gpu_name", lambda: "")                  # stops before any round
    k = _FakeKernel(result)
    real = RR.keep_awake
    monkeypatch.setattr(RR, "keep_awake", lambda: real(k))
    monkeypatch.chdir(runner)
    assert RR.main(["r1"]) == 2
    out = capsys.readouterr().out
    assert k.calls[0] == RR.ES_CONTINUOUS | RR.ES_SYSTEM_REQUIRED
    assert k.calls[-1] == RR.ES_CONTINUOUS and len(k.calls) == 2     # released once, after the stop
    assert (RR.WINDOWS_CHECKLIST in out) == bool(result)
    assert ("could not keep this Windows machine awake" in out) == (not result)


def test_report_checks_round_writes_the_reportable_tree_only():
    import config as C
    from scripts.run_round import CHECKS, ROUNDS, Stop
    spec = ROUNDS["m4-report-checks"]
    assert spec["results"] == [C.RQ1_RESULTS_DIR] and spec["manifest"].startswith(C.RQ1_RESULTS_DIR + "/")
    assert all("--reportable" in cmd for cmd in spec["commands"])
    import os
    path = f"{C.RQ1_RESULTS_DIR}/typing_check.json"
    if not os.path.exists(path):                    # before the round has run: the check reads this path
        with pytest.raises(Stop, match=path):
            CHECKS["typing_frozen_reportable"]()


@pytest.mark.parametrize("module", ["scripts.batch_invariance", "scripts.typing_check", "scripts.typing_survey", "scripts.tabpfn_config"])
def test_reportable_checks_refuse_another_gpu(module, monkeypatch):
    import importlib
    import scripts.run_rq1 as RR
    monkeypatch.setattr(RR, "current_gpu", lambda: "some other GPU")
    m = importlib.import_module(module)
    with pytest.raises(SystemExit):
        m.main(["--reportable"])


def test_decomposition_round_uses_its_own_root_and_the_campaign_streams():
    import config as C
    from scripts.run_rq1 import root_dir
    from scripts.run_round import ROUNDS
    spec = ROUNDS["m4-decomp"]
    cmd = spec["commands"][0]
    assert "--root-tag" in cmd and cmd[cmd.index("--root-tag") + 1] == "decomp"
    assert cmd[cmd.index("--cross-terms") + 1] == "all"
    assert spec["done_file"] == root_dir(C.RQ1_M, C.RQ1_N_QUERIES, "tabpfn", tag="decomp") + "/DECOMP.json"
    assert root_dir(C.RQ1_M, C.RQ1_N_QUERIES, "tabpfn", tag="decomp") != root_dir(C.RQ1_M, C.RQ1_N_QUERIES, "tabpfn")
    assert all(d in C.RQ1_DECOMP_DATASETS for d in (15, 37, 1480, 1464))


def test_root_tag_is_refused_when_it_is_not_a_plain_name():
    from scripts import run_rq1
    with pytest.raises(SystemExit, match="root-tag"):
        run_rq1.main(["--root-tag", "../x"])
