import pytest

from scripts import analyze_rq1 as A


def test_a_filtered_plan_requires_only_its_conditions_and_skips_hypotheses(monkeypatch, tmp_path):
    chunks = [(37, 11, "size-0.25")]
    monkeypatch.setattr(A, "discover", lambda root: chunks)
    monkeypatch.setattr(A, "read_chunk", lambda root, did, seed, cond: ({"d": 8, "code_sha256": "x"}, []))
    monkeypatch.setattr(A, "chunk_rows", lambda meta, records: [{"dataset_id": 37, "seed": 11, "condition": "size-0.25"}])
    monkeypatch.setattr(A, "chunk_discordance", lambda meta, records: [])
    monkeypatch.setattr(A, "summarise", lambda rows: [])
    root = tmp_path / "r"; root.mkdir()
    out = tmp_path / "o"
    ok = A.analyse(str(root), str(out), ["size-0.25"])
    assert ok["errors"] == [] and not (out / "hypotheses.json").exists()
    bad = A.analyse(str(root), str(out), ["size-0.25", "ratio-0.25x"])
    assert any("ratio-0.25x" in e for e in bad["errors"])
    chunks.append((37, 11, "size-0.80"))                  # a chunk outside the filtered plan
    assert any("outside --conditions" in e for e in A.analyse(str(root), str(out), ["size-0.25"])["errors"])
    chunks.pop()
    full = A.analyse(str(root), str(out))
    assert any("no finished chunk" in e for e in full["errors"])
