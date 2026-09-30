"""The RQ1 command reserves COMPLETE for the full plan (the round runner skips a completed round)."""
from __future__ import annotations
import pytest

import config as C
from scripts.run_rq1 import completion_marker

ALL = list(C.RQ1_SEEDS)


@pytest.mark.parametrize("datasets, seeds, conditions, marker, expected", [
    (None, ALL, None, None, "COMPLETE"),
    ([37], ALL, None, None, None),
    (None, ALL[:1], None, None, None),
    (None, ALL, ["size-0.50"], None, None),
    ([37, 1464], ALL[:1], None, "SIGNAL", "SIGNAL"),
    (None, ALL, None, "COMPLETE", "COMPLETE"),
])
def test_completion_marker(datasets, seeds, conditions, marker, expected):
    assert completion_marker(datasets, seeds, conditions, marker) == expected


def test_a_partial_plan_cannot_claim_complete():
    with pytest.raises(SystemExit, match="reserved for the full plan"):
        completion_marker([37], ALL, None, "COMPLETE")


def test_bootstrap_only_on_the_configured_datasets():
    from scripts.run_rq1 import build_plan
    listed = C.RQ1_BOOTSTRAP_DATASETS[0]
    plan = build_plan([{"id": listed, "d": 4}, {"id": 999999, "d": 4}, {"id": 888888, "d": 20}], [11])
    names = {(did, c.name) for did, _, c in plan}
    assert (listed, "bootstrap-1.00") in names
    assert not any(n == "bootstrap-1.00" for did, n in names if did != listed)
    assert (888888, "explainer") in names and (999999, "explainer") not in names   # d > exact limit


def test_config_matches_the_chosen_cost_option():
    assert C.RQ1_EXACT_MAX_D == 10 and C.RQ1_CROSS_TERMS == "reference"
    assert set(C.RQ1_BOOTSTRAP_DATASETS) == {37, 1464}
