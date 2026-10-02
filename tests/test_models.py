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


@pytest.mark.parametrize("freeze, passthrough", [(True, False), (True, True), (False, True), (False, False)])
def test_column_typing_frozen_through_the_inference_config(freeze, passthrough):
    clf = TabPFNContextModel(freeze_column_types=freeze, passthrough_inf=passthrough).build_classifier()
    cfg = clf.inference_config or {}
    assert (cfg.get("MIN_NUMBER_SAMPLES_FOR_CATEGORICAL_INFERENCE") == 10 ** 9) == freeze
    assert (cfg.get("MAX_UNIQUE_FOR_CATEGORICAL_FEATURES") == 10 ** 9) == freeze
    assert bool(cfg.get("PASSTHROUGH_INF")) == passthrough


def test_model_categorical_reads_the_fitted_schema():
    from types import SimpleNamespace
    from src.models import model_categorical
    kind = lambda n: SimpleNamespace(name=n)
    est = SimpleNamespace(inferred_feature_schema_=SimpleNamespace(features=[
        SimpleNamespace(modality=kind("NUMERICAL")), SimpleNamespace(modality=kind("CATEGORICAL")),
        SimpleNamespace(modality=kind("CONSTANT")), SimpleNamespace(modality=kind("CATEGORICAL"))]))
    assert model_categorical(est) == [1, 3]
    assert model_categorical(object()) is None


@pytest.mark.parametrize("fingerprint", [True, False])
def test_fingerprint_switch_reaches_the_inference_config(fingerprint):
    model = TabPFNContextModel(fingerprint=fingerprint)
    cfg = model.build_classifier().inference_config or {}
    assert ("FINGERPRINT_FEATURE" in cfg) == (not fingerprint) and cfg.get("FINGERPRINT_FEATURE", True) == fingerprint
    assert model.describe()["fingerprint"] == fingerprint


def test_tabpfn_accepts_the_fingerprint_key_and_refuses_a_misspelt_one():
    from tabpfn.constants import ModelVersion
    from tabpfn.inference_config import InferenceConfig
    base = InferenceConfig.get_default("multiclass", ModelVersion.V2_5)   # v3.5 keeps its own in the checkpoint
    assert base.FINGERPRINT_FEATURE is True
    assert base.override_with_user_input_and_resolve_auto({"FINGERPRINT_FEATURE": False}).FINGERPRINT_FEATURE is False
    from pydantic import ValidationError
    with pytest.raises(ValidationError, match="FINGERPRINT_FEATUR"):          # a misspelt key fails loudly
        base.override_with_user_input_and_resolve_auto({"FINGERPRINT_FEATUR": False})


def test_resolved_fingerprint_reads_the_fitted_config():
    from types import SimpleNamespace
    from src.models import resolved_fingerprint
    assert resolved_fingerprint(SimpleNamespace(inference_config_=SimpleNamespace(FINGERPRINT_FEATURE=False))) is False
    assert resolved_fingerprint(object()) is None
