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
