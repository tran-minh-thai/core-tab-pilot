"""The TabPFN wrapper passes its settings to the classifier it builds (no weights are loaded)."""
from __future__ import annotations
import pytest

pytest.importorskip("tabpfn")

from src.models import TabPFNContextModel


@pytest.mark.parametrize("indices", [[2, 5], None])
def test_declared_categorical_columns_reach_the_classifier(indices):
    clf = TabPFNContextModel(categorical_features_indices=indices).build_classifier()
    assert clf.categorical_features_indices == indices


@pytest.mark.parametrize("precision, expected", [("float32", "torch.float32"), ("autocast", "autocast"),
                                                 ("auto", "auto"), (None, "torch.float32")])
def test_inference_precision_reaches_the_classifier(precision, expected):
    clf = TabPFNContextModel(inference_precision=precision).build_classifier()
    assert str(clf.inference_precision) == expected


def test_unknown_precision_is_refused():
    with pytest.raises(ValueError, match="unknown inference precision"):
        TabPFNContextModel(inference_precision="float16")
