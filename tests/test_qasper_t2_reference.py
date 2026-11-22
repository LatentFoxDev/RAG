import json
import sys
from types import SimpleNamespace

from research_agent.learning import qasper_t2_reference


def test_chinese_reference_removes_ambiguous_labels_without_injecting_candidates(tmp_path, monkeypatch):
    rows = [{"query": "中文问题", "positive": ["答案", "歧义"], "negative": ["其他", "歧义"]}]
    fake_parquet = SimpleNamespace(read_table=lambda _: SimpleNamespace(to_pylist=lambda: rows))
    monkeypatch.setitem(sys.modules, "pyarrow", SimpleNamespace(parquet=fake_parquet))
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_parquet)
    source = tmp_path / "fixture.parquet"
    source.write_bytes(b"fixture")
    original_hash = qasper_t2_reference.sha256_file
    monkeypatch.setattr(
        qasper_t2_reference,
        "sha256_file",
        lambda path: qasper_t2_reference.SOURCE_SHA if path == source else original_hash(path),
    )
    result = qasper_t2_reference.build(source, tmp_path / "out", limit=1)
    record = json.loads((tmp_path / "out/candidates.jsonl").read_text(encoding="utf-8"))
    assert result["candidate_count"] == 2
    assert len(record["positive_ids"]) == 1
    assert {row["text"] for row in record["candidates"]} == {"答案", "其他"}
