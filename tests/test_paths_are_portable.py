"""No code turns a path into text in a form that depends on the operating system, and every
tracked text file stays plain ASCII.

The measurement machine runs Windows; the code is written on macOS and was first run on Linux.
str() of a path gives "results/x.csv" on one and "results\\x.csv" on the other, so a comparison,
key or artefact field built with it is right where it was written and wrong on the other machine.
A path becomes text through .as_posix(), or stays a path.

open() without an encoding reads with the locale's code page on Windows (Python before 3.15),
not UTF-8. The code opens its own JSON and text files that way, which is safe only while they
are ASCII; the second test keeps them so.

Each scan is itself checked against each form it must catch.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FORMS = {
    "str() of a relative path": re.compile(r"\bstr\([^()]*\.relative_to\("),
    "os.sep in built text": re.compile(r"\bos\.sep\b"),
    "a path split on '/' or '\\\\'": re.compile(r"\.split\(\s*(['\"])(/|\\\\)\1\s*\)"),
}
ALLOWED = re.compile(r"\bids\s*=")              # display names of parametrised tests are never compared
TEXT_SUFFIXES = (".py", ".json", ".jsonl", ".txt", ".md", ".csv", ".ipynb", ".toml", ".cfg", ".ini", ".yml", ".yaml")


def offending_lines(text: str) -> list[tuple[int, str, str]]:
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        code = line.split("#", 1)[0]
        if ALLOWED.search(code):
            continue
        for name, pattern in FORMS.items():
            if pattern.search(code):
                found.append((number, name, line.strip()))
    return found


def non_ascii(data: bytes) -> int:
    """Number of bytes outside ASCII."""
    return sum(b > 127 for b in data)


def _tracked(pattern: str = "") -> list[str]:
    out = subprocess.run(["git", "ls-files"] + ([pattern] if pattern else []), cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return out.split()


def test_no_source_file_builds_os_dependent_path_text() -> None:
    names = [n for n in _tracked("*.py") if n != "tests/test_paths_are_portable.py"]
    assert len(names) >= 50, f"only {len(names)} Python files listed; the listing is wrong"
    problems = [f"{name}:{number}: {form}: {line}"
                for name in names
                for number, form, line in offending_lines((ROOT / name).read_text(encoding="utf-8"))]
    assert not problems, "use .as_posix() to turn a path into text:\n  " + "\n  ".join(problems)


def test_every_tracked_text_file_is_ascii() -> None:
    names = [n for n in _tracked() if n.endswith(TEXT_SUFFIXES)]
    assert len(names) >= 100, f"only {len(names)} text files listed; the listing is wrong"
    problems = [f"{n}: {k} non-ASCII bytes" for n in names if (k := non_ascii((ROOT / n).read_bytes()))]
    assert not problems, "keep tracked text ASCII (Windows reads it with a code page):\n  " + "\n  ".join(problems)


def test_the_scans_catch_each_form_and_spare_the_portable_ones() -> None:
    assert offending_lines("names = sorted(str(p.relative_to(root)) for p in files)")
    assert offending_lines("key = 'results' + os.sep + name")
    assert offending_lines("parts = path_text.split('/')")
    assert offending_lines('parts = path_text.split("\\\\")')
    assert not offending_lines("names = sorted(p.relative_to(root).as_posix() for p in files)")
    assert not offending_lines("@pytest.mark.parametrize('p', FILES, ids=lambda p: str(p.relative_to(ROOT)))")
    assert not offending_lines("# str(p.relative_to(root)) is what broke on Windows")
    assert non_ascii("\u0110".encode()) == 2 and non_ascii("\u2014".encode()) == 3 and non_ascii(b"plain") == 0
