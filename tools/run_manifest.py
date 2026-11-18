"""
Write a provenance manifest next to a run's artifacts.

A result without a manifest cannot be traced back to the code that produced it, so this is
run for every measurement, including quick exploratory ones: the quick run is exactly the
one whose number gets quoted later.

The manifest records the commit, whether the working tree was clean, the interpreter and
library versions, the machine, and a checksum of every input file given.

    python -m tools.run_manifest --out results/ --label pilot_a_seed11 \
        --data results-invariant/locked_datasets.json

    # refuse to write if the working tree has uncommitted changes
    python -m tools.run_manifest --out results/ --label x --require-clean

Importing it instead:

    from tools.run_manifest import write_manifest
    write_manifest("results", "pilot_a_seed11", data_files=[...], extra={...})
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, subprocess, sys, datetime


def _git(*args):
    """Run a git command, returning None when git is unavailable or this is not a repo."""
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state():
    """Return the commit and the working-tree state.

    'tree' is one of 'clean', 'MODIFIED (n files)', or 'unknown'. It is written into the
    artifact so the state is visible in the file itself, not only checked at the gate: a
    commit hash recorded from a dirty tree describes code that never ran, which is worse
    than recording nothing.
    """
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return {"commit": None, "branch": None, "tree": "unknown"}
    status = _git("status", "--porcelain")
    if status is None:
        tree = "unknown"
    elif status == "":
        tree = "clean"
    else:
        tree = f"MODIFIED ({len(status.splitlines())} files)"
    return {"commit": commit, "branch": _git("rev-parse", "--abbrev-ref", "HEAD"), "tree": tree}


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def posix_name(path):
    """Path with '/' separators, independent of the operating system."""
    return str(path).replace("\\", "/")


def code_hash(roots=("src", "scripts", "tools", "config.py")):
    """Hash of the source tree. This is what distinguishes 'the old number was wrong' from
    'the code changed since then'; without it an argument about an old number cannot end.

    File names enter the hash with '/' separators, and .gitattributes checks source files out
    with LF line endings, so one commit gives one hash on macOS, Linux and Windows."""
    h = hashlib.sha256()
    files = []
    for root in roots:
        if os.path.isfile(root):
            files.append(root)
        elif os.path.isdir(root):
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [d for d in dirnames if d != "__pycache__"]
                files.extend(os.path.join(dirpath, f) for f in filenames if f.endswith(".py"))
    for name, fp in sorted((posix_name(fp), fp) for fp in files):
        h.update(name.encode()); h.update(sha256(fp).encode())
    return {"code_sha256": h.hexdigest(), "n_files": len(files)}


def library_versions():
    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "sklearn", "pandas", "tabpfn", "shapiq",
                 "tabpfn_extensions", "lightgbm", "xgboost", "openml", "imblearn", "lime",
                 "torch"):
        try:
            mod = __import__(name)
        except Exception:
            versions[name] = None
            continue
        v = getattr(mod, "__version__", None)
        if v is None:                       # e.g. lime: no __version__, but the distribution knows it
            try:
                from importlib.metadata import version
                v = version({"sklearn": "scikit-learn", "imblearn": "imbalanced-learn"}.get(name, name))
            except Exception:
                v = "unknown"
        versions[name] = v
    return versions


def tabpfn_weights():
    """The TabPFN weights the pinned configuration resolves to, with the checkpoint's sha256
    when the file is present locally. The version alone is not enough: the same version name
    can be re-released, and the package default moves between releases."""
    import config as C
    out = {"version": C.TABPFN_MODEL_VERSION, "checkpoint": C.TABPFN_CHECKPOINT,
           "path": None, "sha256": None}
    try:
        from src.models import TabPFNContextModel
        path = str(TabPFNContextModel().build_classifier().model_path)
    except Exception as e:                       # tabpfn missing, or checkpoint mismatch
        out["error"] = f"{type(e).__name__}: {e}"
        return out
    out["path"] = path
    if os.path.exists(path):
        out["sha256"] = sha256(path)
    return out


def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            return {"cuda": True, "device": torch.cuda.get_device_name(0)}
        return {"cuda": False, "device": None}
    except Exception:
        return {"cuda": None, "device": None}


def _environment():
    """The fields the measurement environment locks, as this machine has them."""
    from tools.machine_info import current_env
    errors = []
    env = current_env(errors)
    return {**env, "unreadable": errors}


def redact_paths(obj, places):
    """Replace every occurrence of the given directories in the strings of obj (nested dicts and
    lists) by placeholders, the most specific first, e.g. the repository root by '<repo>' and the
    home directory by '~'. A manifest that carries a machine's absolute paths names that machine's
    user and layout in a published artifact. Returns the new object and the number of replacements."""
    count = 0

    def walk(o):
        nonlocal count
        if isinstance(o, dict):
            return {k: walk(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [walk(v) for v in o]
        if isinstance(o, str):
            hit = False
            for path, placeholder in places:
                for form in {path, posix_name(path)}:
                    if form and form in o:
                        count += o.count(form)
                        o = o.replace(form, placeholder)
                        hit = True
            if hit:                      # the rest of a redacted Windows path: '\\' becomes '/'
                o = posix_name(o)
        return o
    return walk(obj), count


def _path_placeholders():
    root = _git("rev-parse", "--show-toplevel") or os.path.abspath(os.curdir)
    home = os.path.expanduser("~")
    places = [(os.path.abspath(root), "<repo>")]
    if home and os.path.dirname(home) != home:                  # not a filesystem root
        places.append((home, "~"))
    return places


def write_manifest(out_dir, label, data_files=(), extra=None, require_clean=False):
    """Write <out_dir>/run_meta_<label>.json and return its path."""
    git = git_state()
    if require_clean and git["tree"] != "clean":
        raise SystemExit(
            f"refusing to run: working tree is '{git['tree']}' (expected 'clean').\n"
            f"  repository: {os.path.abspath(os.curdir)}\n"
            f"  commit:     {git['commit']}\n"
            f"Commit or stash the changes first, so the recorded commit describes the code "
            f"that actually ran.")
    if git["tree"] != "clean":
        print(f"[!] working tree is '{git['tree']}'. The recorded commit {git['commit']} "
              f"does NOT fully describe the code being run.", file=sys.stderr)

    import config as C
    manifest = {
        "label": label,
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "argv": sys.argv,
        "git": git,
        "code": code_hash(),
        "preset": C.PRESET,
        "results_dir": C.RESULTS_DIR,
        "config": {k: getattr(C, k) for k in
                   ("SEEDS", "N_QUERIES", "M_RESAMPLES", "SHAP_MAX_BUDGET",
                    "N_PERM_REPEATS", "N_NEIGHBORHOOD", "K_EXPLAINER", "CTRL_N_QUERIES",
                    "WEIGHT_SCOPE", "WA_LABEL_SOURCE", "STANDARDIZE", "QUERY_MODE",
                    "TABPFN_MODEL_VERSION", "TABPFN_CHECKPOINT", "TABPFN_INFERENCE_PRECISION", "SHAP_REMOVAL",
                    "WA_BATCHED_PERMUTATION")},
        "tabpfn_weights": tabpfn_weights(),
        "libraries": library_versions(),
        "gpu": gpu_info(),
        "environment": _environment(),
        "machine": {"node": platform.node(), "platform": platform.platform(),
                    "machine": platform.machine(), "processor": platform.processor()},
        "data": {fp: (sha256(fp) if os.path.exists(fp) else None) for fp in data_files},
    }
    if extra:
        manifest["extra"] = extra
    manifest, n = redact_paths(manifest, _path_placeholders())
    manifest["paths_redacted"] = n
    os.makedirs(out_dir, exist_ok=True)
    fp = os.path.join(out_dir, f"run_meta_{label}.json")
    with open(fp, "w") as f:
        json.dump(manifest, f, indent=2)
    return fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="directory to write into (default: by PRESET)")
    ap.add_argument("--label", required=True, help="short name for this run")
    ap.add_argument("--data", nargs="*", default=[], help="input files to checksum")
    ap.add_argument("--require-clean", action="store_true",
                    help="exit non-zero when the working tree has uncommitted changes")
    args = ap.parse_args()
    import config as C
    fp = write_manifest(args.out or C.RESULTS_DIR, args.label,
                        data_files=args.data, require_clean=args.require_clean)
    print(f"wrote {fp}")


if __name__ == "__main__":
    main()
