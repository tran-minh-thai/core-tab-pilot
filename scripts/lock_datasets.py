"""
Freeze the dataset list according to the selection rule in config. RUN ONCE.
Writes results-invariant/locked_datasets.json. The list is not changed afterwards; if it
ever has to change, record the change and the reason first.

    python -m scripts.lock_datasets
"""
from __future__ import annotations
import os
import config as C
from src import data as D


def main(out=None):
    out = out or os.path.join(C.INVARIANT_DIR, "locked_datasets.json")
    if os.path.exists(out):
        print(f"{out} already exists - not overwriting the locked list.")
        print("IDs:", D.load_locked(out))
        return
    ids = D.select_cc18(C.CC18_MAX_SAMPLES, C.CC18_MAX_FEATURES,
                        C.CC18_BINARY_ONLY, limit=C.N_DATASETS_PILOT_A)
    D.lock_datasets(out, ids, meta={
        "rule": f"OpenML-CC18, binary, n<={C.CC18_MAX_SAMPLES}, d<={C.CC18_MAX_FEATURES}, "
                f"sorted by dataset id asc, first {C.N_DATASETS_PILOT_A}",
    })
    print("Locked:", ids, "->", out)


if __name__ == "__main__":
    main()
