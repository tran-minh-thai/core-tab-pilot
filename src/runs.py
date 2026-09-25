"""
Loading per-seed result files.

Main runs are written as <prefix>_<seed>.json; ablations as <prefix><tag>_<seed>.json, for
example pilot_b_globalw_11.json. A glob on '<prefix>_*.json' matches BOTH, and keying the
result by the trailing seed let an ablation silently replace the main run of the same seed.
Only files whose name is exactly <prefix>_<digits>.json are loaded here; every other file
that the loose pattern would have matched is reported by name.
"""
from __future__ import annotations
import glob
import json
import os
import re


def load_seed_runs(results_dir: str, prefix: str, tag: str = "", verbose: bool = True) -> dict:
    """Return {seed: parsed JSON} for <results_dir>/<prefix><tag>_<seed>.json."""
    exact = re.compile(rf"^{re.escape(prefix + tag)}_(\d+)\.json$")
    out, skipped = {}, []
    for fp in sorted(glob.glob(os.path.join(results_dir, f"{prefix}*.json"))):
        m = exact.match(os.path.basename(fp))
        if m is None:
            skipped.append(os.path.basename(fp))
            continue
        with open(fp) as f:
            out[int(m.group(1))] = json.load(f)
    if verbose and skipped:
        print(f"  [{prefix}{tag}] loaded {len(out)} file(s); not part of this series: "
              + ", ".join(skipped))
    return out
