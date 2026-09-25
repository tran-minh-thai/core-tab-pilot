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
