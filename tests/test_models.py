"""The TabPFN wrapper passes its settings to the classifier it builds (no weights are loaded)."""
from __future__ import annotations
import pytest

pytest.importorskip("tabpfn")

from src.models import TabPFNContextModel


@pytest.mark.parametrize("indices", [[2, 5], None])
def test_declared_categorical_columns_reach_the_classifier(indices):
    clf = TabPFNContextModel(categorical_features_indices=indices).build_classifier()
    assert clf.categorical_features_indices == indices
