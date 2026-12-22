"""
Run one round of experiments end to end and push the results, so that whoever runs it needs
a single command:

    python -m scripts.run_round m1-probes
    python -m scripts.run_round m2-duplication-check m2-resampling-check m2-rq1   # in order
    python -m scripts.run_round m1-probes --dry-run             # print the plan, run nothing

Steps: check the Python version, install the pinned requirements, check the GPU, run the
tests, then for each round: run its commands (applying its stop rules after each), commit ONLY
its result directories and push. Anything else modified in the working tree stops the round
before committing, so a run can never push code changes.

A round whose manifest is already in the upstream branch has been run and pushed before; it is
skipped instead of being run a second time over its own results (--rerun overrides this). So
the same command can simply be repeated after a disconnect.

A round that stops after its commands have started still has its files saved: they are moved
to <results dir>/stopped/<round>-<UTC time>/ with the reason in STOP.txt, and pushed. A stop
rule protects the rounds that follow, not the evidence of why it fired. A result file that was
already in the repository and got overwritten is restored, so a stop never alters published
results; and since the manifest leaves its usual place, the round is not taken as done.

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
import time
import urllib.request

PY = sys.executable

# Paths the rounds write, derived from the same config values the scripts read, so that a
# change of paradigm or precision cannot leave the runner looking for a stale file name.
import config as _C
_RESULTS = _C.RESULTS_DIR
_PROBE_TAG = f"{_C.SHAP_REMOVAL}_{_C.TABPFN_INFERENCE_PRECISION}_n500_d9"
_RQ1_PROBE_ROOT = f"{_RESULTS}/rq1_M{_C.RQ1_M}_nq{_C.RQ1_N_QUERIES}"
_RQ1_ROOT = f"{_C.RQ1_RESULTS_DIR}/rq1_M{_C.RQ1_M}_nq{_C.RQ1_N_QUERIES}"
_RQ2_PROBE_ROOT = f"{_RESULTS}/rq2_nq{_C.RQ2_N_QUERIES}"
_RQ2_ROOT = f"{_C.RQ2_RESULTS_DIR}/rq2_nq{_C.RQ2_N_QUERIES}"

# One entry per round. "stops" maps the index of a command to the checks run after it.
ROUNDS = {
    # Which inference precision scores a row the same whatever else shares the call: repeat,
    # call size, companions, and the effect on exact Shapley rankings (fp16 autocast, float32).
    "m1-precision-check": {
        "commands": [["-m", "scripts.batch_invariance"]],
        "stops": {},
        "results": [_RESULTS],
        "manifest": f"{_RESULTS}/run_meta_batch_invariance.json",
    },
    "m1-probes": {
        "commands": [
            ["-m", "scripts.timing_probe", "--n", "500", "--d", "9", "--k", "30"],
            ["-m", "scripts.timing_probe", "--n", "700", "--d", "20", "--k", "5"],
            ["-m", "scripts.timing_probe", "--shap-removal", "recontextualize",
             "--n", "500", "--d", "9", "--k", "1"],
        ],
        "stops": {0: ["batch_independence"]},
        "results": ["results-probe"],
        "manifest": f"{_RESULTS}/run_meta_timing_probe_{_PROBE_TAG}.json",
    },
    # Bootstrap at the full pool versus sampling without replacement at half the pool: same
    # between-context variability of Shapley rankings? Exact Shapley values, two datasets.
    # RQ1 on two datasets and one seed, as a probe (written to the probe tree): to see the size of
    # the effect before the hypotheses of the campaign are registered. The campaign runs these
    # chunks again in the reportable tree.
    "m2-rq1-signal": {
        "commands": [["-m", "scripts.typing_check"],
                     ["-m", "scripts.run_rq1", "--probe", "--datasets", "37", "1464", "--seeds",
                      str(_C.RQ1_SEEDS[0]), "--marker", "SIGNAL"]],
        "stops": {0: ["typing_frozen"]},
        "results": [_RESULTS],
        "done_file": f"{_RQ1_PROBE_ROOT}/SIGNAL.json",
    },
    # Whether TabPFN depends on its context only through the distribution of the context rows
    # (reordering or repeating every row changes nothing): the premise of the first-order law of
    # rank disagreement registered for RQ1. Not a stop rule: the campaign does not rest on it.
    "m2-duplication-check": {
        "commands": [["-m", "scripts.duplication_check"]],
        "stops": {},
        "results": [_RESULTS],
        "manifest": f"{_RESULTS}/run_meta_duplication_check.json",
    },
    # The duplication check again with TabPFN's fingerprint column turned off, after recording the
    # configuration TabPFN resolves (for v3.5 it is stored in the checkpoint).
    "m2-duplication-check-nofp": {
        "commands": [["-m", "scripts.tabpfn_config"], ["-m", "scripts.duplication_check", "--no-fingerprint"]],
        "stops": {},
        "results": [_RESULTS],
        "manifest": f"{_RESULTS}/run_meta_duplication_check_nofp.json",
    },
    # Evidence: the duplication check with TabPFN's default configuration on every RQ1 seed, into
    # the reportable tree (registered 2026-10-02 as a descriptive RQ1 analysis).
    "m2-evidence": {
        "commands": [["-m", "scripts.duplication_check", "--reportable", "--seed", str(s)] for s in _C.RQ1_SEEDS],
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "manifest": f"{_C.RQ1_RESULTS_DIR}/run_meta_duplication_check_s{_C.RQ1_SEEDS[-1]}.json",
    },
    # The ablation without TabPFN's fingerprint column where it acts (rows repeated with different
    # labels): the whole RQ1 plan of the two bootstrap datasets, and the bootstrap check.
    "m2-rq1-nofp": {
        "commands": [["-m", "scripts.run_rq1", "--no-fingerprint", "--datasets",
                      *[str(d) for d in _C.RQ1_BOOTSTRAP_DATASETS], "--marker", "ABLATION", "--max-minutes", "30"]],
        "repeat_minutes": 600,
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "done_file": f"{_RQ1_ROOT}_nofp/ABLATION.json",
    },
    "m2-resampling-check-nofp": {
        "commands": [["-m", "scripts.resampling_check", "--no-fingerprint"]],
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "manifest": f"{_C.RQ1_RESULTS_DIR}/run_meta_resampling_check_M10_nq20_s20_nofp.json",
    },
    # The full RQ1 plan, resumable: within one session it runs in goes of 30 minutes and pushes after
    # each, for up to 10 hours, so a lost session costs at most one go; the same command continues
    # in the next session, and the round is done once COMPLETE.json is.
    "m2-rq1": {
        "commands": [["-m", "scripts.run_rq1", "--max-minutes", "30"]],
        "repeat_minutes": 600,
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "done_file": f"{_RQ1_ROOT}/COMPLETE.json",
    },
    # RQ2 on two datasets (one with categorical columns) and one seed, as a probe: checks the
    # pipeline on TabPFN, measures its time, and the share of evaluation sets holding both labels.
    "m3-rq2-signal": {
        "commands": [["-m", "scripts.run_rq2", "--probe", "--datasets", "37", "31", "--seeds",
                      str(_C.RQ2_SEEDS[0]), "--marker", "SIGNAL"]],
        "stops": {},
        "results": [_RESULTS],
        "done_file": f"{_RQ2_PROBE_ROOT}/SIGNAL.json",
    },
    # The RQ2 campaign, resumable like the RQ1 one: goes of 30 minutes, pushed after each.
    "m3-rq2": {
        "commands": [["-m", "scripts.run_rq2", "--max-minutes", "30"]],
        "repeat_minutes": 600,
        "stops": {},
        "results": [_C.RQ2_RESULTS_DIR],
        "done_file": f"{_RQ2_ROOT}/COMPLETE.json",
    },
    # The bootstrap-versus-half-pool check of 2026-09-29 again, on the locked tables with the RQ1
    # loader, into the reportable tree on the measurement GPU (its first run, with the earlier
    # loader and tables, stays in the probe tree).
    "m2-resampling-check": {
        "commands": [["-m", "scripts.resampling_check"]],
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "manifest": f"{_C.RQ1_RESULTS_DIR}/run_meta_resampling_check_M10_nq20_s20.json",
    },
    # The measurements the thesis report cites from its checks, on the measurement GPU: batch
    # independence at each precision, the frozen column typing, and how often TabPFN's own
    # typing would differ across contexts drawn like the RQ1 ones.
    "m4-report-checks": {
        "commands": [["-m", "scripts.tabpfn_config", "--reportable"],
                     ["-m", "scripts.batch_invariance", "--reportable"], ["-m", "scripts.typing_check", "--reportable"],
                     *[["-m", "scripts.duplication_check", "--reportable", "--no-fingerprint", "--seed", str(s)]
                       for s in _C.RQ1_SEEDS],
                     ["-m", "scripts.typing_survey", "--reportable"]],
        "stops": {2: ["typing_frozen_reportable"]},
        "results": [_C.RQ1_RESULTS_DIR],
        "manifest": f"{_C.RQ1_RESULTS_DIR}/run_meta_typing_survey.json",
    },
    # The model-versus-baseline decomposition at the smallest size and the strongest class shift, on
    # the exact-Shapley datasets: the campaign recorded it at the reference size only. Same seeds
    # and random streams as the campaign, so the contexts are the campaign's; a separate root.
    "m4-decomp": {
        "commands": [["-m", "scripts.run_rq1", "--datasets", *[str(d) for d in _C.RQ1_DECOMP_DATASETS],
                      "--conditions", "size-0.25", "ratio-0.25x", "--cross-terms", "all", "--root-tag", "decomp",
                      "--marker", "DECOMP", "--max-minutes", "30"]],
        "repeat_minutes": 600,
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "done_file": f"{_RQ1_ROOT}_decomp/DECOMP.json",
    },
    # Exact Shapley values for the three datasets explained approximately in the campaign, over the
    # coalitions of the features that differ from the baseline (the others are null players). First
    # the checks of that path against the full enumeration, the stored contexts and probabilities,
    # and one timed credit-g context; a failed check stops before the campaign. Then the campaign
    # into its own root, in goes of 30 minutes pushed after each, for at most 12 hours; credit-g last.
    "m5-exact-check": {
        "commands": [["-m", "scripts.exact_active_check", "--reportable"]],
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "manifest": f"{_C.RQ1_RESULTS_DIR}/run_meta_exact_active_check.json",
    },
    "m5-exact": {
        "commands": [["-m", "scripts.run_rq1", "--exact-active", "--root-tag", "exact", "--datasets", "29", "46938",
                      "31", "--marker", "EXACT", "--max-minutes", "30"]],
        "repeat_minutes": 720,
        "stops": {},
        "results": [_C.RQ1_RESULTS_DIR],
        "done_file": f"{_RQ1_ROOT}_exact/EXACT.json",
    },
}

BATCH_TOL = 1e-5
BATCH_FILE = f"{_RESULTS}/timing_probe_{_PROBE_TAG}.json"


class Stop(Exception):
    """A pre-declared stop rule fired: report the message and push nothing."""


ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
WINDOWS_CHECKLIST = ("This Windows machine is kept awake while the rounds run. Before a long run, also: "
                     "pause Windows Update for the whole campaign (a restart loses the current go "
                     "without any message), choose a high-performance power plan, and keep the machine "
                     "plugged in.")


class keep_awake:
    """On Windows, keep the system from sleeping while the rounds run, and let it sleep again
    afterwards (SetThreadExecutionState); elsewhere, do nothing. A sleep halfway through a go
    loses that go silently, so this lives in the runner, not in the instructions."""

    def __init__(self, kernel=None):
        if kernel is None and sys.platform == "win32":
            import ctypes
            kernel = ctypes.windll.kernel32
        self.kernel = kernel

    def __enter__(self) -> bool:
        if self.kernel is None:
            return False
        if not self.kernel.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            raise Stop("could not keep this Windows machine awake (SetThreadExecutionState returned 0)")
        return True

    def __exit__(self, *exc) -> bool:
        if self.kernel is not None:
            self.kernel.SetThreadExecutionState(ES_CONTINUOUS)
        return False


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


TYPING_FILE = f"{_RESULTS}/typing_check.json"


def check_typing_frozen(path: str = TYPING_FILE) -> str:
    """The fitted TabPFN must treat exactly the declared columns as categorical in every context."""
    if not os.path.exists(path):
        raise Stop(f"typing check: {path} was not written")
    with open(path) as f:
        r = json.load(f)
    if not r.get("contexts"):
        raise Stop(f"typing check: {path} holds no context, nothing was checked")
    if not r.get("frozen"):
        raise Stop(f"typing check: with the typing frozen, TabPFN still re-typed columns in some context "
                   f"(declared {r.get('declared')}); see {path}")
    if not r.get("discriminates"):
        return (f"typing check passed on {len(r['contexts'])} contexts, but UNTESTED: TabPFN's own inference "
                f"also kept the declared list, so this data could not show a difference")
    return f"typing check passed: declared columns kept in {len(r['contexts'])}/{len(r['contexts'])} contexts"


CHECKS = {"batch_independence": check_batch_independence, "typing_frozen": check_typing_frozen,
          "typing_frozen_reportable": lambda: check_typing_frozen(f"{_C.RQ1_RESULTS_DIR}/typing_check.json")}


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


def changes_under(paths: list[str], dirs: list[str]) -> list[str]:
    """The changed paths inside the given result directories."""
    return [p for p in paths if any(p == d or p.startswith(d.rstrip("/") + "/") for d in dirs)]


def unexpected_changes(paths: list[str], allowed: list[str]) -> list[str]:
    """Changed paths that are outside the allowed directories."""
    inside = lambda path: any(path == a or path.startswith(a.rstrip("/") + "/") for a in allowed)
    return [p for p in paths if not inside(p)]


def status_paths(every_file: bool = False) -> list[str]:
    """Changed paths; with every_file, an untracked directory is listed file by file."""
    cmd = ["git", "status", "--porcelain", "-z"] + (["--untracked-files=all"] if every_file else [])
    raw = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout   # never stripped
    return changed_paths(raw)


def done_file(spec: dict) -> str:
    """The file whose presence upstream means the round is finished: its manifest, or for a
    round that takes several runs, the completion file it writes at the end."""
    return spec.get("done_file") or spec["manifest"]


def pushed_in(path: str) -> str | None:
    """Short hash of the upstream commit that last touched `path`, or None if the upstream
    branch does not contain it. Without an upstream (a local-only clone) HEAD is used."""
    ref = "@{u}"
    if subprocess.run(["git", "rev-parse", "--verify", "-q", ref], capture_output=True).returncode:
        ref = "HEAD"
    if subprocess.run(["git", "cat-file", "-e", f"{ref}:{path}"], capture_output=True).returncode:
        return None
    return git("log", "-1", "--format=%h", ref, "--", path) or None


def commit_and_push(paths: list[str], message: str) -> str:
    git("add", "--", *paths)
    git("commit", "-q", "-m", message)
    try:
        git("push", "-q")
    except subprocess.CalledProcessError:
        git("pull", "-q", "--rebase")                        # someone pushed meanwhile
        git("push", "-q")
    return git("rev-parse", "--short", "HEAD")


def save_stopped(name: str, spec: dict, reason: str, push: bool = True) -> str | None:
    """Move the files a stopped round wrote into a stopped/ folder with STOP.txt and push them.

    Returns the folder, or None when the round wrote nothing."""
    import datetime
    import shutil
    changed = [p for p in status_paths(every_file=True) if not unexpected_changes([p], spec["results"])]
    changed = [p for p in changed if os.path.isfile(p) and "/stopped/" not in p]
    if not changed:
        return None
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = spec["results"][0].rstrip("/")
    dest = f"{root}/stopped/{name}-{stamp}"
    if "done_file" in spec:
        # A round run in several goes writes self-checking pieces (each with its completion
        # marker): keep the finished ones where the next run looks for them, drop the unfinished
        # temporary files, and record the stop beside them.
        for p in changed:
            if p.endswith(".partial"):
                os.remove(p)
        os.makedirs(dest, exist_ok=True)
        with open(os.path.join(dest, "STOP.txt"), "w") as f:
            f.write(f"round: {name}\ncommit: {git('rev-parse', 'HEAD')}\nreason: {reason}\n"
                    f"finished pieces kept in place; the same command continues the round\n")
        if push:
            sha = commit_and_push(spec["results"], f"Save the progress of stopped round {name}")
            print(f"SAVED the progress of the stopped round in place, reason in {dest} ({sha})", flush=True)
        return dest
    tracked = set(git("ls-files", "--", *spec["results"]).split("\n"))
    for p in changed:
        target = os.path.join(dest, os.path.relpath(p, root))
        os.makedirs(os.path.dirname(target), exist_ok=True)
        if p in tracked:                                     # keep the published version in place
            shutil.copy2(p, target)
            git("checkout", "--", p)
        else:
            shutil.move(p, target)
    with open(os.path.join(dest, "STOP.txt"), "w") as f:
        f.write(f"round: {name}\ncommit: {git('rev-parse', 'HEAD')}\nreason: {reason}\n"
                f"files: {len(changed)}\n")
    if push:
        sha = commit_and_push([dest], f"Save the files of stopped round {name}")
        print(f"SAVED the files of the stopped round in {dest} ({sha})", flush=True)
    else:
        print(f"SAVED the files of the stopped round in {dest} (not pushed)", flush=True)
    return dest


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
    running = None                                           # the round whose commands have started
    awake = keep_awake()
    try:
        if awake.__enter__():
            print(WINDOWS_CHECKLIST, flush=True)
        if not (3, 12) <= sys.version_info[:2] <= (3, 14):
            raise Stop(f"Python {sys.version.split()[0]} is not supported (need 3.12 to 3.14)")
        allowed = sorted({d for name in args.rounds for d in ROUNDS[name]["results"]})
        dirty = unexpected_changes(status_paths(), allowed)
        if dirty:
            raise Stop("working tree has changes outside the result directories: " + ", ".join(dirty))
        start_head = git("rev-parse", "HEAD")
        todo = []
        for name in args.rounds:
            sha = None if args.rerun else pushed_in(done_file(ROUNDS[name]))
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
            login = github_login() or "coretab-runner"       # committer of results, set before any
            git("config", "user.name", login)                # commit, including a stopped round's
            git("config", "user.email", f"{login}@users.noreply.github.com")
        for name in todo:
            spec = ROUNDS[name]
            round_start, go, sha = time.time(), 0, None
            while True:                            # one go, or several for a round with repeat_minutes
                go += 1
                # A push that had to rebase may have brought in code pushed by someone else. The
                # tests above ran on the code at start_head, so a later round (or go) must not run
                # on anything else: stop, and let the repeated command test the new code and skip
                # the rounds already pushed.
                moved = unexpected_changes(git("diff", "--name-only", start_head, "HEAD").split(), allowed)
                if moved:
                    raise Stop(f"code on the branch changed during this run ({', '.join(moved)}); round "
                               f"{name} was not started on untested code. Run the same command again: "
                               f"the rounds already pushed are skipped")
                print(f"===== round {name} =====" + (f" (go {go})" if spec.get("repeat_minutes") else ""),
                      flush=True)
                running = name
                for i, cmd in enumerate(spec["commands"]):
                    run([PY, *cmd])
                    for check in spec["stops"].get(i, []):
                        print(CHECKS[check](), flush=True)
                if "manifest" in spec:
                    with open(spec["manifest"]) as f:
                        print("code_sha256 =", json.load(f)["code"]["code_sha256"], flush=True)
                running = None
                unfinished = not os.path.exists(done_file(spec))
                if args.no_push:
                    break
                dirty = unexpected_changes(status_paths(), spec["results"])
                if dirty:
                    raise Stop(f"round {name} changed files outside its result directories: "
                               + ", ".join(dirty))
                if not changes_under(status_paths(every_file=True), spec["results"]):
                    if unfinished:
                        raise Stop(f"round {name} added no result in go {go} and is not finished")
                    break
                sha = commit_and_push(spec["results"], f"Add results of round {name} on {gpu or 'CPU'}"
                                      + (" (partial)" if unfinished else ""))
                print(f"PUSHED {name} {sha}", flush=True)
                if (not unfinished or not spec.get("repeat_minutes")
                        or (time.time() - round_start) / 60 >= spec["repeat_minutes"]):
                    break
            if args.no_push:
                done.append(f"{name} not pushed")
                continue
            done.append(f"{name} PUSHED {sha}" + (" (NOT FINISHED: run the same command again)"
                                                  if unfinished else ""))
        unfinished_rounds = [d for d in done if "NOT FINISHED" in d]
        print(("CONTINUE: " if unfinished_rounds else "DONE: ") + "; ".join(done))
        return 0
    except Stop as e:
        _save_quietly(running, str(e), args)
        print(f"{_before_stop(done)}STOP: {e}\nNo further round was run. Send this message to "
              f"the supervisor.", flush=True)
        return 2
    except subprocess.CalledProcessError as e:
        reason = f"command failed with exit code {e.returncode}: {' '.join(map(str, e.cmd))}"
        _save_quietly(running, reason, args)
        print(f"{_before_stop(done)}STOP: {reason}\nNo further round was run. Send the output "
              f"above to the supervisor.", flush=True)
        return 3
    finally:
        awake.__exit__(None, None, None)


def _save_quietly(running: str | None, reason: str, args) -> None:
    """Save a stopped round's files; a failure here is reported but never hides the stop."""
    if running is None:
        return
    try:
        if not save_stopped(running, ROUNDS[running], reason, push=not args.no_push):
            print(f"round {running} wrote no file before it stopped", flush=True)
    except Exception as err:                                  # noqa: BLE001
        print(f"could not save the files of the stopped round {running}: {err}", flush=True)


def _before_stop(done: list[str]) -> str:
    """Rounds finished before the stop, so a stop in round 2 does not hide that round 1 was pushed."""
    return ("Finished before the stop: " + "; ".join(done) + "\n") if done else ""


if __name__ == "__main__":
    sys.exit(main())
