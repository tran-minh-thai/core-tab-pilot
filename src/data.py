"""
Dataset selection and loading under a fixed, pre-declared rule:
10 binary classification tasks from OpenML-CC18 with n<=3000 and d<=50, taken in
ascending OpenML dataset id order. The resulting list is written to disk once by
scripts/lock_datasets.py and is not changed afterwards.
"""
from __future__ import annotations
import json
import os
import numpy as np


def select_cc18(max_samples=3000, max_features=50, binary_only=True, limit=10):
    """Return dataset ids in ascending order that satisfy the selection rule. Needs `openml`."""
    import openml
    suite = openml.study.get_suite("OpenML-CC18")
    chosen = []
    for did in sorted(suite.data):
        try:
            ds = openml.datasets.get_dataset(did, download_data=False,
                                             download_qualities=True,
                                             download_features_meta_data=True)
            q = ds.qualities or {}
            n = int(q.get("NumberOfInstances", 1e18))
            d = int(q.get("NumberOfFeatures", 1e18)) - 1  # drop the target column
            k = int(q.get("NumberOfClasses", 99))
        except Exception:
            continue
        if n <= max_samples and d <= max_features and (not binary_only or k == 2):
            chosen.append(did)
        if len(chosen) >= limit:
            break
    return chosen


def lock_datasets(path, ids, meta=None):
    """Write the locked dataset list to disk (done once)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump({"dataset_ids": list(ids), "meta": meta or {}}, f, indent=2)
    return path


def load_locked(path):
    with open(path) as f:
        return json.load(f)["dataset_ids"]


def split_and_scale(X, y, test_size=0.3, seed=0, standardize=True):
    """
    Split into train/test and then standardise. The original W-Araucana implementation
    standardises; without it the raw feature scales dominate the weighted Euclidean
    distance and the weights have no effect. The scaler is fit on TRAIN only and applied
    to both splits, which avoids the leakage present when fitting on all of X.
    """
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size,
                                          stratify=y, random_state=seed)
    if standardize:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    return Xtr, Xte, ytr, yte


def load_dataset(did):
    """Load (X, y) as numpy arrays with the label encoded as binary {0,1}. Needs `openml`."""
    import openml
    ds = openml.datasets.get_dataset(did)
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="array")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    classes = np.unique(y)
    y01 = (y == classes[-1]).astype(int)
    return X, y01
