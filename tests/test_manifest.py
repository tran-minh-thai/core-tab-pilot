"""The manifest's code hash must not depend on the operating system that computes it."""
from __future__ import annotations
import hashlib
import os
import subprocess

from tools import run_manifest as RM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_windows_separators_are_normalised():
    assert RM.posix_name("src\\models.py") == "src/models.py"
    assert RM.posix_name("src/models.py") == "src/models.py"


def test_code_hash_matches_an_independent_recomputation(monkeypatch):
    """Recompute the hash from git's own file list (always '/'-separated) and compare."""
    monkeypatch.chdir(ROOT)
    listed = subprocess.run(["git", "ls-files", "--", "src", "scripts", "tools", "config.py"],
                            capture_output=True, text=True, check=True).stdout.split()
    names = sorted(n for n in listed if n.endswith(".py"))
    untracked = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "--",
                                "src", "scripts", "tools"],
                               capture_output=True, text=True, check=True).stdout.split()
    names = sorted(set(names) | {n for n in untracked if n.endswith(".py")})
    h = hashlib.sha256()
    for n in names:
        h.update(n.encode())
        h.update(hashlib.sha256(open(n, "rb").read()).hexdigest().encode())
    got = RM.code_hash()
    assert got["n_files"] == len(names) > 0
    assert got["code_sha256"] == h.hexdigest()


def test_source_files_are_checked_out_with_lf():
    out = subprocess.run(["git", "check-attr", "eol", "text", "--", "src/models.py",
                          "results-probe/pilot_a_11.json"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert "src/models.py: eol: lf" in out
    assert "results-probe/pilot_a_11.json: text: unset" in out


def test_manifest_names_no_absolute_path_of_this_machine(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    home = os.path.dirname(ROOT)            # the repository inside the home directory, wherever it is
    monkeypatch.setenv("HOME", home); monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.setattr("sys.argv", [os.path.join(ROOT, "scripts", "run_rq1.py"), "--probe"])
    fp = RM.write_manifest(str(tmp_path), "redact", extra={"cache": os.path.join(home, ".cache", "x"),
                                                           "nested": [{"root": ROOT}]})
    text = open(fp).read()
    import json
    m = json.loads(text)
    assert ROOT not in text and home not in text
    assert m["argv"][0] == "<repo>/scripts/run_rq1.py" and m["extra"]["cache"] == "~/.cache/x"
    assert m["extra"]["nested"][0]["root"] == "<repo>" and m["paths_redacted"] >= 3


def test_redaction_counts_and_prefers_the_most_specific_path():
    obj = {"a": "/h/u/repo/x", "b": ["/h/u/y", "/h/u/repo"], "c": 3}
    got, n = RM.redact_paths(obj, [("/h/u/repo", "<repo>"), ("/h/u", "~")])
    assert got == {"a": "<repo>/x", "b": ["~/y", "<repo>"], "c": 3} and n == 3
    assert RM.redact_paths({"w": "C:\\Users\\me\\repo\\s.py"}, [("C:\\Users\\me\\repo", "<repo>")])[0]["w"] \
        == "<repo>/s.py"                                  # was '<repo>\\s.py' until 2026-11-17


def test_every_manifest_records_the_locked_environment_fields(tmp_path):
    import json
    import tools.machine_info as MI
    fp = RM.write_manifest(str(tmp_path), "env")
    env = json.load(open(fp))["environment"]
    assert set(MI.LOCKED) <= set(env) and isinstance(env["unreadable"], list)
    assert env["python"] and (env["nvidia_driver"] is not None or any("nvidia-smi" in e for e in env["unreadable"]))


def test_a_redacted_windows_path_keeps_no_backslash():
    """On Windows the repository root is 'D:\\work\\repo': once replaced, the rest of the path
    must use '/' too, or a manifest written there differs from one written on macOS."""
    out, n = RM.redact_paths({"argv": ["D:\\work\\repo\\scripts\\run_rq1.py", "--probe"],
                              "other": "a\\b"}, [("D:\\work\\repo", "<repo>")])
    assert n == 1 and out["argv"] == ["<repo>/scripts/run_rq1.py", "--probe"]
    assert out["other"] == "a\\b"                       # a string without a machine path is left alone


def test_result_roots_use_slashes_on_every_system(monkeypatch):
    import scripts.run_rq1 as R1
    import scripts.run_rq2 as R2
    import ntpath
    monkeypatch.setattr(os.path, "join", ntpath.join)   # what os.path.join does on Windows
    for root in (R1.root_dir(10, 20, "tabpfn"), R1.root_dir(10, 20, "sklearn", fingerprint=False),
                 R2.root_dir(30, "tabpfn"), R2.root_dir(30, "sklearn")):
        assert "\\" not in root and "/" in root
