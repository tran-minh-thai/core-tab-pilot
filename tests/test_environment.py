"""Pinned environment: requirements.txt, config.ENV and the TabPFN weights must agree."""
from __future__ import annotations
import importlib.metadata as md
import os
import re

import pytest

import config as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _requirement_pins():
    pins = {}
    with open(os.path.join(ROOT, "requirements.txt")) as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            m = re.fullmatch(r"([A-Za-z0-9_.\-]+)(\[[^\]]*\])?==([^\s]+)", line)
            assert m, f"requirements.txt line is not an exact pin: {line!r}"
            pins[m.group(1).lower()] = m.group(3)
    return pins


def test_every_requirement_is_pinned_and_matches_config_env():
    pins = _requirement_pins()
    env = {k.lower(): v for k, v in C.ENV.items()}
    assert len(pins) > 0
    assert pins == env, f"requirements.txt and config.ENV disagree: {pins} vs {env}"


def test_installed_versions_match_the_pins():
    checked = 0
    for name, version in _requirement_pins().items():
        try:
            installed = md.version(name)
        except md.PackageNotFoundError:
            continue                      # the smoke-test environment need not have everything
        assert installed == version, f"{name}: installed {installed}, pinned {version}"
        checked += 1
    assert checked >= 4, f"only {checked} pinned packages are installed; nothing was compared"


def test_shap_removal_setting_is_a_valid_choice():
    assert C.SHAP_REMOVAL in C.SHAP_REMOVAL_CHOICES


def test_tabpfn_resolves_to_the_pinned_checkpoint():
    pytest.importorskip("tabpfn")
    from src.models import TabPFNContextModel
    clf = TabPFNContextModel().build_classifier()           # no weights are loaded here
    assert os.path.basename(str(clf.model_path)) == C.TABPFN_CHECKPOINT
    assert clf.fit_mode == "fit_with_cache"


def test_a_different_weights_version_is_refused():
    pytest.importorskip("tabpfn")
    from src.models import TabPFNContextModel
    with pytest.raises(RuntimeError, match="checkpoint mismatch"):
        TabPFNContextModel(model_version="v2").build_classifier()


def test_inf_adapter_gets_passthrough_inf():
    pytest.importorskip("tabpfn")
    from src.models import TabPFNContextModel
    clf = TabPFNContextModel(passthrough_inf=True).build_classifier()
    assert clf.inference_config["PASSTHROUGH_INF"] is True       # other keys: frozen column typing
