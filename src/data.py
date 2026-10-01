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


# ---------- Phase 1: tables with declared categorical columns and missing values ----------
#
# Phase 1 datasets carry categorical columns and missing values, which the Phase 0 loader above
# turns into bare float codes with NaN. The policy below is applied to every dataset alike:
#   - a column whose values are all missing, or that takes a single value, is dropped (it cannot
#     inform any model), and the reason is recorded;
#   - a categorical column is kept as its category codes 0..k-1 in the order OpenML declares
#     them, and its index is reported, so that TabPFN is told it is categorical and the Shapley
#     baseline of the column is its mode rather than the mean of its codes;
#   - a missing value is filled once, before any model sees the data, with the median (numerical)
#     or the mode (categorical) of the TRAINING part of the split only; TabPFN, the surrogates
#     and LIME then all see the same complete rows, which the fidelity comparison requires;
#   - columns are standardised with the training mean and standard deviation, as in Phase 0,
#     and the transform is kept so that surrogate rules can be read in original units.
from dataclasses import dataclass, field


@dataclass
class Table:
    did: int
    name: str
    X: np.ndarray                      # float; categorical columns hold codes; NaN = missing
    y: np.ndarray                      # 0/1, positive = the last declared class (as in Phase 0)
    feature_names: list
    categorical: list                  # indices of the categorical columns of X
    categories: dict                   # column name -> category labels in code order
    dropped: dict                      # column name -> reason
    positive_label: str


def table_from_frame(X, y, categorical_mask, did: int = 0, name: str = "") -> Table:
    """Build a Table from a feature DataFrame, a target Series and a per-column categorical flag."""
    import pandas as pd
    X = X.copy()
    cat_flag = dict(zip(X.columns, categorical_mask))
    dropped = {}
    for c in list(X.columns):
        if X[c].isna().all():
            dropped[c] = "all values missing"
        elif X[c].nunique(dropna=True) <= 1:
            dropped[c] = "constant"
    X = X.drop(columns=list(dropped))
    cols, categorical, categories = [], [], {}
    for j, c in enumerate(X.columns):
        if cat_flag[c]:
            s = X[c] if isinstance(X[c].dtype, pd.CategoricalDtype) else X[c].astype("category")
            codes = s.cat.codes.to_numpy().astype(float)
            codes[codes < 0] = np.nan                          # pandas codes a missing value as -1
            cols.append(codes)
            categorical.append(j)
            categories[c] = [str(v) for v in s.cat.categories]
        else:
            cols.append(pd.to_numeric(X[c], errors="raise").to_numpy(dtype=float))
    ys = y if isinstance(y.dtype, pd.CategoricalDtype) else y.astype("category")
    labels = [str(v) for v in ys.cat.categories]
    if len(labels) != 2 or ys.isna().any():
        raise ValueError(f"{name}: expected a binary target without missing labels, got {labels}")
    y01 = (ys.cat.codes.to_numpy() == len(labels) - 1).astype(int)
    Xa, names = np.column_stack(cols), list(X.columns)
    # a column that copies an earlier one carries no information of its own, and its attribution
    # would be split with the original at the model's whim; keep the first of each copy
    _, pairs = duplicate_column_pairs(Xa, categorical)
    copies = {}
    for i, j in pairs:
        if i not in copies and j not in copies:
            copies[j] = i
    if copies:
        keep = [k for k in range(len(names)) if k not in copies]
        dropped.update({names[j]: f"copy of {names[i]}" for j, i in sorted(copies.items())})
        categories = {c: v for c, v in categories.items() if names.index(c) in keep}
        categorical = [keep.index(k) for k in categorical if k in keep]
        Xa, names = Xa[:, keep], [names[k] for k in keep]
    return Table(did=did, name=name, X=Xa, y=y01, feature_names=names,
                 categorical=categorical, categories=categories, dropped=dropped,
                 positive_label=labels[-1])


def load_table(did: int) -> Table:
    """Load an OpenML dataset as a Table. Needs `openml` and network access (or its cache)."""
    import openml
    ds = openml.datasets.get_dataset(did)
    X, y, mask, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
    return table_from_frame(X, y, mask, did=did, name=ds.name)


def _mode(v: np.ndarray) -> float:
    """Most frequent value; ties go to the smallest value (np.unique order), as in shapiq."""
    values, counts = np.unique(v, return_counts=True)
    return float(values[np.argmax(counts)])


@dataclass
class Split:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    categorical: list
    fill: np.ndarray                   # per-column fill value, original units, from TRAIN only
    mean: np.ndarray                   # standardisation, from the imputed TRAIN part
    scale: np.ndarray
    train_index: np.ndarray
    test_index: np.ndarray
    n_imputed: dict = field(default_factory=dict)

    def to_original(self, Z) -> np.ndarray:
        """Map standardised rows back to original units (e.g. rule thresholds)."""
        return np.asarray(Z, dtype=float) * self.scale + self.mean


def split_table(t: Table, seed: int, test_size: float = 0.3, standardize: bool = True) -> Split:
    """Stratified split, then impute and standardise with statistics of the training part only.

    On a table with no missing value this gives the same rows and values as split_and_scale."""
    from sklearn.model_selection import train_test_split
    idx_tr, idx_te = train_test_split(np.arange(len(t.y)), test_size=test_size, stratify=t.y,
                                      random_state=seed)
    Xtr, Xte = t.X[idx_tr].copy(), t.X[idx_te].copy()
    cat = set(t.categorical)
    fill = np.empty(t.X.shape[1])
    for j in range(t.X.shape[1]):
        observed = Xtr[~np.isnan(Xtr[:, j]), j]
        if observed.size == 0:
            raise ValueError(f"{t.name}: column {t.feature_names[j]!r} has no observed value in the "
                             f"training part of seed {seed}; nothing to impute it from")
        fill[j] = _mode(observed) if j in cat else float(np.median(observed))
    n_imp = {"train": int(np.isnan(Xtr).sum()), "test": int(np.isnan(Xte).sum())}
    for A in (Xtr, Xte):
        r, c = np.where(np.isnan(A))
        A[r, c] = fill[c]
    if standardize:
        mean = Xtr.mean(axis=0)
        scale = Xtr.std(axis=0)
        scale[scale == 0] = 1.0                        # as sklearn's StandardScaler
        Xtr, Xte = (Xtr - mean) / scale, (Xte - mean) / scale
    else:
        mean, scale = np.zeros(t.X.shape[1]), np.ones(t.X.shape[1])
    return Split(X_train=Xtr, X_test=Xte, y_train=t.y[idx_tr], y_test=t.y[idx_te],
                 categorical=list(t.categorical), fill=fill, mean=mean, scale=scale,
                 train_index=idx_tr, test_index=idx_te, n_imputed=n_imp)



def duplicate_column_pairs(X, categorical=()) -> tuple[int, list]:
    """Pairs of columns that carry the same information: the same rows are missing, and on the
    other rows one column is an exact copy of the other up to
      - an affine map, when both columns are numeric (b = alpha * a + beta, e.g. a unit change);
      - a relabelling of the values, when either column is categorical. A one-to-one
        correspondence says something only if some value repeats: two columns whose values are
        all distinct correspond one-to-one on any sample, so such a pair is not reported.
    Constant columns are not pairs. Returns the number of pairs checked and the duplicated
    pairs (i, j), i < j."""
    X = np.asarray(X, dtype=float)
    cat = set(categorical or ())
    d = X.shape[1]
    found = []
    for i in range(d):
        for j in range(i + 1, d):
            missing = np.isnan(X[:, i])
            if not np.array_equal(missing, np.isnan(X[:, j])):
                continue
            a, b = X[~missing, i], X[~missing, j]
            n_a, n_b = len(np.unique(a)), len(np.unique(b))
            if n_a < 2 or n_b < 2:
                continue
            if i in cat or j in cat:
                copy = n_a == n_b == len(np.unique(np.column_stack([a, b]), axis=0)) < len(a)
            else:
                alpha, beta = np.polyfit(a, b, 1)
                copy = bool(np.max(np.abs(b - (alpha * a + beta))) <= 1e-9 * max(1.0, np.max(np.abs(b))))
            if copy:
                found.append((i, j))
    return d * (d - 1) // 2, found


def frozen_categorical(X_pool, declared, max_unique_numeric: int | None = None) -> list:
    """The categorical columns of a training pool, decided once: the declared ones, plus every
    other column with at most max_unique_numeric distinct values in the pool (default:
    config.CATEGORICAL_MAX_UNIQUE_NUMERIC). Every context drawn from the pool then uses this list."""
    if max_unique_numeric is None:
        import config as C
        max_unique_numeric = C.CATEGORICAL_MAX_UNIQUE_NUMERIC
    X_pool = np.asarray(X_pool, dtype=float)
    low = {j for j in range(X_pool.shape[1]) if len(np.unique(X_pool[:, j])) <= max_unique_numeric}
    return sorted(set(declared or ()) | low)
