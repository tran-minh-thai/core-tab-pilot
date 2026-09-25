"""Ablation result files must never be mixed into a main series."""
from __future__ import annotations
import json

from src.runs import load_seed_runs


def _write(path, fidelity):
    path.write_text(json.dumps([{"dataset_id": 15, "fidelity": fidelity}]))


def test_ablation_file_does_not_replace_the_main_run(tmp_path, capsys):
    _write(tmp_path / "pilot_b_11.json", 0.9)
    _write(tmp_path / "pilot_b_globalw_11.json", 0.1)
    _write(tmp_path / "pilot_b_22.json", 0.8)
    runs = load_seed_runs(str(tmp_path), "pilot_b")
    assert sorted(runs) == [11, 22]
    assert runs[11][0]["fidelity"] == 0.9
    assert "pilot_b_globalw_11.json" in capsys.readouterr().out   # skipped files are named


def test_ablation_series_is_loadable_by_its_tag(tmp_path):
    _write(tmp_path / "pilot_b_11.json", 0.9)
    _write(tmp_path / "pilot_b_globalw_11.json", 0.1)
    runs = load_seed_runs(str(tmp_path), "pilot_b", tag="_globalw", verbose=False)
    assert list(runs) == [11] and runs[11][0]["fidelity"] == 0.1


def test_empty_directory_gives_no_runs(tmp_path):
    assert load_seed_runs(str(tmp_path), "pilot_a") == {}
