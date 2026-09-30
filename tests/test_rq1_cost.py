"""The RQ1 cost projection counts the fits and calls the runner makes."""
from __future__ import annotations
import pytest

from scripts.rq1_cost import chunk_seconds, shap_seconds
from src.rq1 import Condition

U = {"fit": 2.0, "row": 0.001, "shap9": 1.0, "shap20": 3.2}


def test_exact_chunk_counts_standard_and_cross_calls():
    size = Condition("size-0.50", "size", 0.5)
    # M fits + (M standard + 2(M-1) cross) calls of n_queries * 2^d rows
    assert chunk_seconds(U, size, d=4, M=10, n_queries=30, exact=True, cross=True) == pytest.approx(
        10 * 2.0 + (10 + 18) * 30 * 16 * 0.001)
    assert chunk_seconds(U, size, d=4, M=10, n_queries=30, exact=True, cross=False) == pytest.approx(
        10 * 2.0 + 10 * 30 * 16 * 0.001)


def test_approximate_and_explainer_chunks():
    assert shap_seconds(U, 9) == 1.0 and shap_seconds(U, 20) == pytest.approx(3.2)
    assert shap_seconds(U, 31) == pytest.approx(5.4)                 # linear past the last probe
    ratio = Condition("ratio-0.50x", "ratio", 0.5, 0.5)
    assert chunk_seconds(U, ratio, d=20, M=10, n_queries=30, exact=False, cross=False) == pytest.approx(
        10 * 2.0 + 10 * 30 * 3.2)
    expl = Condition("explainer", "explainer", 0.5)
    assert chunk_seconds(U, expl, d=20, M=10, n_queries=30, exact=False, cross=False) == pytest.approx(
        2.0 + 10 * 30 * 3.2)


def test_projection_counts_the_bootstrap_chunks_of_the_listed_datasets():
    import config as C
    from scripts.rq1_cost import project
    listed = C.RQ1_BOOTSTRAP_DATASETS[0]
    ds = [{"id": listed, "name": "listed", "d": 4}, {"id": 999999, "name": "other", "d": 4}]
    rows = {r["id"]: r for r in project(ds, U, seeds=[1, 2], M=10, n_queries=30, exact_max_d=10, cross_terms="reference")}
    base = len(C.RQ1_SIZE_LEVELS) + len(C.RQ1_CLASS_RATIO_LEVELS)
    assert rows[999999]["chunks"] == 2 * base and rows[listed]["chunks"] == 2 * (base + 1)
    # the bootstrap chunk costs what a size chunk without cross terms costs
    assert rows[listed]["hours"] - rows[999999]["hours"] == pytest.approx(
        2 * (10 * 2.0 + 10 * 30 * 16 * 0.001) / 3600)
