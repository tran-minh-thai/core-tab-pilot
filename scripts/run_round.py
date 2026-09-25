"""
Run one round of experiments end to end and push the results, so that whoever runs it needs
a single command:

    python -m scripts.run_round m1-probes
    python -m scripts.run_round m1-probes m1-resampling-check   # several rounds, in order
    python -m scripts.run_round m1-probes --dry-run             # print the plan, run nothing

Steps: check the Python version, install the pinned requirements, check the GPU, run the
tests, then for each round: run its commands (applying its stop rules after each), commit ONLY
its result directories and push. Anything else modified in the working tree stops the round
before committing, so a run can never push code changes.

A round whose manifest is already in the upstream branch has been run and pushed before; it is
skipped instead of being run a second time over its own results (--rerun overrides this). So
the same command can simply be repeated after a disconnect.

Pushing uses whatever git credentials the clone was made with (on Colab: the credential
helper set at clone time, which reads the token from the GH_TOKEN environment variable).
The token is never printed or written to a file by this script.
"""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
import urllib.request

PY = sys.executable

# One entry per round. "stops" maps the index of a command to the checks run after it.
ROUNDS = {
    "m1-probes": {
        "commands": [
            ["-m", "scripts.timing_probe", "--n", "500", "--d", "9", "--k", "30"],
            ["-m", "scripts.timing_probe", "--n", "700", "--d", "20", "--k", "5"],
            ["-m", "scripts.timing_probe", "--shap-removal", "recontextualize",
             "--n", "500", "--d", "9", "--k", "1"],
        ],
        "stops": {0: ["batch_independence"]},
        "results": ["results-probe"],
        "manifest": "results-probe/run_meta_timing_probe_impute_n500_d9.json",
    },
    # Bootstrap at the full pool versus sampling without replacement at half the pool: same
    # between-context variability of Shapley rankings? Exact Shapley values, two datasets.
    "m1-resampling-check": {
        "commands": [["-m", "scripts.resampling_check"]],
        "stops": {},
        "results": ["results-probe"],
        "manifest": "results-probe/run_meta_resampling_check_M10_nq20_s20.json",
    },
}

BATCH_TOL = 1e-5
BATCH_FILE = "results-probe/timing_probe_impute_n500_d9.json"


class Stop(Exception):
    """A pre-declared stop rule fired: report the message and push nothing."""


def check_batch_independence(path: str = BATCH_FILE, tol: float = BATCH_TOL) -> str:
    """Exact batched SHAP is valid only if TabPFN scores each row independently of the batch."""
    if not os.path.exists(path):
        raise Stop(f"batch check: {path} was not written")
    with open(path) as f:
        diff = json.load(f).get("batch_vs_single_maxdiff")
    if diff is None:
        raise Stop(f"batch check: {path} has no batch_vs_single_maxdiff (exact SHAP not timed)")
    if not diff <= tol:
        raise Stop(f"batch vs one-by-one max |diff| = {diff:.3e} > {tol:.0e}: TabPFN does not "
                   f"score rows independently of the batch, so exact batched SHAP is not valid")
    return f"batch check passed: max |diff| = {diff:.3e} <= {tol:.0e}"


CHECKS = {"batch_independence": check_batch_independence}


def changed_paths(raw: str) -> list[str]:
    """Paths in `git status --porcelain -z` output. A rename or copy lists both paths.

    The -z form is parsed instead of the text form because the text form starts with a
    status column that may begin with a space: stripping the output shifts the first entry
    by one character and silently corrupts its path."""
    tokens = raw.split("\0")
    paths, i = [], 0
    while i < len(tokens):
        tok = tokens[i]
        if len(tok) > 3:
            paths.append(tok[3:])
            if tok[0] in "RC":                               # followed by the original path
                i += 1
                paths.append(tokens[i])
        i += 1
    return paths


def unexpected_changes(paths: list[str], allowed: list[str]) -> list[str]:
    """Changed paths that are outside the allowed directories."""
    inside = lambda path: any(path == a or path.startswith(a.rstrip("/") + "/") for a in allowed)
    return [p for p in paths if not inside(p)]


def status_paths() -> list[str]:
    raw = subprocess.run(["git", "status", "--porcelain", "-z"], check=True,
                         capture_output=True, text=True).stdout      # never stripped
    return changed_paths(raw)


def pushed_in(path: str) -> str | None:
    """Short hash of the upstream commit that last touched `path`, or None if the upstream
    branch does not contain it. Without an upstream (a local-only clone) HEAD is used."""
    ref = "@{u}"
    if subprocess.run(["git", "rev-parse", "--verify", "-q", ref], capture_output=True).returncode:
        ref = "HEAD"
    if subprocess.run(["git", "cat-file", "-e", f"{ref}:{path}"], capture_output=True).returncode:
        return None
    return git("log", "-1", "--format=%h", ref, "--", path) or None


def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=True, **kw)


def git(*args) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def gpu_name() -> str:
    out = subprocess.run([PY, "-c", "import torch; print(torch.cuda.get_device_name(0) "
                          "if torch.cuda.is_available() else '')"],
                         capture_output=True, text=True)
    return out.stdout.strip()


def github_login() -> str | None:
    """GitHub login of the token owner, used as the commit author; None if unavailable."""
    token = os.environ.get("GH_TOKEN")
    if not token:
        return None
    req = urllib.request.Request("https://api.github.com/user",
                                 headers={"Authorization": f"Bearer {token}",
                                          "Accept": "application/vnd.github+json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r).get("login")
    except Exception:
        return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds", nargs="+", choices=sorted(ROUNDS), metavar="round",
                    help="one or more of: " + ", ".join(sorted(ROUNDS)))
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--allow-cpu", action="store_true", help="do not require a CUDA GPU")
    ap.add_argument("--no-push", action="store_true", help="run everything but do not commit or push")
    ap.add_argument("--rerun", action="store_true", help="run a round even if it was already pushed")
    args = ap.parse_args(argv)

    setup = [[PY, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
             [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]]
    if args.dry_run:
        print("setup:")
        for i, c in enumerate(setup):
            print(f"  {i + 1}. {' '.join(c)}")
        for name in args.rounds:
            spec = ROUNDS[name]
            print(f"round {name}:")
            for i, c in enumerate(spec["commands"]):
                print(f"  {i + 1}. {' '.join([PY, *c])}")
            print(f"  then commit {', '.join(spec['results'])} and push")
        return 0

    done = []
    try:
        if not (3, 12) <= sys.version_info[:2] <= (3, 14):
            raise Stop(f"Python {sys.version.split()[0]} is not supported (need 3.12 to 3.14)")
        allowed = sorted({d for name in args.rounds for d in ROUNDS[name]["results"]})
        dirty = unexpected_changes(status_paths(), allowed)
        if dirty:
            raise Stop("working tree has changes outside the result directories: " + ", ".join(dirty))
        start_head = git("rev-parse", "HEAD")
        todo = []
        for name in args.rounds:
            sha = None if args.rerun else pushed_in(ROUNDS[name]["manifest"])
            if sha:
                done.append(f"{name} SKIPPED (already pushed in {sha})")
                print(f"round {name}: already pushed in {sha}, skipped (--rerun runs it again)",
                      flush=True)
            else:
                todo.append(name)
        if todo:
            run(setup[0])                                    # pinned requirements
            gpu = gpu_name()
            if not gpu and not args.allow_cpu:
                raise Stop("no CUDA GPU (on Colab: Runtime > Change runtime type > T4 GPU)")
            run(setup[1])                                    # tests
        for name in todo:
            spec = ROUNDS[name]
            # A push that had to rebase may have brought in code pushed by someone else. The
            # tests above ran on the code at start_head, so a later round must not run on
            # anything else: stop, and let the repeated command test the new code and skip the
            # rounds already pushed.
            moved = unexpected_changes(git("diff", "--name-only", start_head, "HEAD").split(), allowed)
            if moved:
                raise Stop(f"code on the branch changed during this run ({', '.join(moved)}); round "
                           f"{name} was not started on untested code. Run the same command again: "
                           f"the rounds already pushed are skipped")
            print(f"===== round {name} =====", flush=True)
            for i, cmd in enumerate(spec["commands"]):
                run([PY, *cmd])
                for check in spec["stops"].get(i, []):
                    print(CHECKS[check](), flush=True)
            with open(spec["manifest"]) as f:
                print("code_sha256 =", json.load(f)["code"]["code_sha256"], flush=True)
            if args.no_push:
                done.append(f"{name} not pushed")
                continue
            dirty = unexpected_changes(status_paths(), spec["results"])
            if dirty:
                raise Stop(f"round {name} changed files outside its result directories: "
                           + ", ".join(dirty))
            login = github_login() or "coretab-runner"
            git("config", "user.name", login)
            git("config", "user.email", f"{login}@users.noreply.github.com")
            git("add", *spec["results"])
            git("commit", "-q", "-m", f"Add results of round {name} on {gpu or 'CPU'}")
            try:
                git("push", "-q")
            except subprocess.CalledProcessError:
                git("pull", "-q", "--rebase")                # someone pushed meanwhile
                git("push", "-q")
            sha = git("rev-parse", "--short", "HEAD")
            print(f"PUSHED {name} {sha}", flush=True)
            done.append(f"{name} PUSHED {sha}")
        print("DONE: " + "; ".join(done))
        return 0
    except Stop as e:
        print(f"{_before_stop(done)}STOP: {e}\nNothing further was pushed. Send this message to "
              f"the supervisor.", flush=True)
        return 2
    except subprocess.CalledProcessError as e:
        print(f"{_before_stop(done)}STOP: command failed with exit code {e.returncode}: "
              f"{' '.join(map(str, e.cmd))}\nNothing further was pushed. Send the output above to "
              f"the supervisor.", flush=True)
        return 3


def _before_stop(done: list[str]) -> str:
    """Rounds finished before the stop, so a stop in round 2 does not hide that round 1 was pushed."""
    return ("Finished before the stop: " + "; ".join(done) + "\n") if done else ""


if __name__ == "__main__":
    sys.exit(main())
