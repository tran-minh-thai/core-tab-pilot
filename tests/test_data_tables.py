"""The Phase 1 table loader: dropped columns, categorical codes, train-only imputation."""
from __future__ import annotations
import numpy as np
import pandas as pd
import pytest

from src.data import split_and_scale, split_table, table_from_frame


def _frame(n=60, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "age": rng.normal(50, 10, n),
        "sex": pd.Categorical(rng.choice(["F", "M"], n), categories=["F", "M"]),
        "grade": pd.Categorical(rng.choice(["low", "mid", "high"], n), categories=["low", "mid", "high"]),
        "empty": [np.nan] * n,
        "same": [1.0] * n,
        "lab": rng.normal(1, 0.2, n),
    })
    X.loc[[3, 7, 11], "age"] = np.nan
    X.loc[[5, 9], "grade"] = np.nan
    y = pd.Series(pd.Categorical(rng.choice(["neg", "pos"], n, p=[0.6, 0.4]), categories=["neg", "pos"]))
    return X, y, [False, True, True, False, False, False]


def test_columns_dropped_with_reasons_and_categories_coded():
    X, y, mask = _frame()
    t = table_from_frame(X, y, mask, name="toy")
    assert t.dropped == {"empty": "all values missing", "same": "constant"}
    assert t.feature_names == ["age", "sex", "grade", "lab"] and t.categorical == [1, 2]
    assert t.categories == {"sex": ["F", "M"], "grade": ["low", "mid", "high"]}
    assert np.isnan(t.X[[5, 9], 2]).all() and np.isnan(t.X[[3, 7, 11], 0]).all()
    assert set(np.unique(t.X[~np.isnan(t.X[:, 2]), 2])) <= {0.0, 1.0, 2.0}
    assert t.positive_label == "pos" and np.array_equal(t.y, (y == "pos").to_numpy().astype(int))


def test_a_copied_column_is_dropped_and_the_first_kept():
    X, y, mask = _frame()
    X.insert(1, "age_months", X["age"] * 12)                      # numeric copy, after its original
    X["grade_again"] = X["grade"].cat.rename_categories(["L", "M", "H"])   # relabelled copy, at the end
    X["lab2"] = X["lab"] * 3 - 1                                  # a copy of a copy target:
    X["lab3"] = X["lab"] + 5                                      # both refer to lab, the first kept
    t = table_from_frame(X, y, [False, False] + mask[1:] + [True, False, False], name="toy")
    assert t.feature_names == ["age", "sex", "grade", "lab"] and t.categorical == [1, 2]
    assert t.categories == {"sex": ["F", "M"], "grade": ["low", "mid", "high"]}
    assert t.dropped == {"empty": "all values missing", "same": "constant", "age_months": "copy of age",
                         "grade_again": "copy of grade", "lab2": "copy of lab", "lab3": "copy of lab"}
    plain = table_from_frame(*_frame()[:2], mask)
    assert np.array_equal(t.X, plain.X, equal_nan=True)            # the kept columns are untouched


def test_imputation_uses_training_rows_only():
    X, y, mask = _frame()
    t = table_from_frame(X, y, mask)
    s = split_table(t, seed=1, standardize=False)
    assert not np.isnan(s.X_train).any() and not np.isnan(s.X_test).any()
    raw_tr = t.X[s.train_index]
    assert s.fill[0] == pytest.approx(np.nanmedian(raw_tr[:, 0]))
    # changing every test row must not move any fill value
    t2 = table_from_frame(X, y, mask)
    t2.X[s.test_index] = t2.X[s.test_index] * 3 + 7
    assert np.array_equal(split_table(t2, seed=1, standardize=False).fill, s.fill)
    assert s.n_imputed["train"] + s.n_imputed["test"] == 5


def test_categorical_fill_is_a_category_and_ties_go_to_the_smallest_code():
    X = pd.DataFrame({"c": pd.Categorical(["a", "b", "b", "a", None, "c", "c", None] * 5,
                                          categories=["a", "b", "c"]),
                      "x": np.arange(40, dtype=float)})
    y = pd.Series(pd.Categorical(["n", "p"] * 20, categories=["n", "p"]))
    t = table_from_frame(X, y, [True, False])
    s = split_table(t, seed=0, test_size=0.25, standardize=False)
    obs = t.X[s.train_index, 0]; obs = obs[~np.isnan(obs)]
    values, counts = np.unique(obs, return_counts=True)
    assert s.fill[0] == values[np.argmax(counts)] and s.fill[0] in (0.0, 1.0, 2.0)


def test_standardisation_round_trip_and_train_moments():
    X, y, mask = _frame(seed=2)
    s = split_table(table_from_frame(X, y, mask), seed=3)
    assert np.allclose(s.X_train.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(s.X_train.std(axis=0), 1, atol=1e-12)
    raw = s.to_original(s.X_test)
    assert np.allclose(raw[:, 1], np.round(raw[:, 1]))          # categorical codes come back whole


def test_same_rows_and_values_as_the_phase0_loader_without_missing_values():
    rng = np.random.default_rng(4)
    X = pd.DataFrame(rng.normal(size=(80, 5)), columns=list("abcde"))
    y = pd.Series(pd.Categorical(rng.choice(["0", "1"], 80), categories=["0", "1"]))
    t = table_from_frame(X, y, [False] * 5)
    s = split_table(t, seed=11)
    Xtr, Xte, ytr, yte = split_and_scale(X.to_numpy(), t.y, seed=11)
    assert np.array_equal(s.y_train, ytr) and np.array_equal(s.y_test, yte)
    assert np.abs(s.X_train - Xtr).max() < 1e-12 and np.abs(s.X_test - Xte).max() < 1e-12


def test_a_column_unobserved_in_training_is_refused():
    # z is observed in two rows only (two values, so it is not dropped as constant)
    X = pd.DataFrame({"x": np.arange(20, dtype=float), "z": [np.nan] * 18 + [1.0, 2.0]})
    y = pd.Series(pd.Categorical(["n", "p"] * 10, categories=["n", "p"]))
    t = table_from_frame(X, y, [False, False])
    assert t.feature_names == ["x", "z"]
    with pytest.raises(ValueError, match="no observed value"):
        for seed in range(50):                     # some seed puts the only observed z in test
            split_table(t, seed=seed)


def test_non_binary_target_is_refused():
    X = pd.DataFrame({"x": np.arange(9, dtype=float)})
    y = pd.Series(pd.Categorical(["a", "b", "c"] * 3))
    with pytest.raises(ValueError, match="binary target"):
        table_from_frame(X, y, [False])


def test_frozen_categorical_adds_low_cardinality_columns_only():
    from src.data import frozen_categorical
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=200),                      # continuous
                         rng.integers(0, 3, 200),                   # 3 values: categorical
                         rng.integers(0, 4, 200),                   # 4 values: numeric
                         rng.integers(0, 2, 200),                   # 2 values: categorical
                         rng.integers(0, 12, 200)])                 # declared, 12 values
    assert frozen_categorical(X, [4], max_unique_numeric=3) == [1, 3, 4]
    assert frozen_categorical(X, [], max_unique_numeric=3) == [1, 3]
    assert frozen_categorical(X, [4], max_unique_numeric=4) == [1, 2, 3, 4]
