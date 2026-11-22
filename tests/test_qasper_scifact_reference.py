import json

from research_agent.learning.qasper_scifact_reference import build


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_fixed_scifact_candidates_do_not_inject_missing_positive(tmp_path):
    dataset, qasper, output = tmp_path / "dataset", tmp_path / "qasper", tmp_path / "out"
    dataset.mkdir()
    qasper.mkdir()
    write_rows(
        dataset / "corpus.jsonl",
        [{"id": str(i), "title": f"doc {i}", "text": f"abstract {i}"} for i in range(11)],
    )
    write_rows(dataset / "queries.jsonl", [{"query_id": "q", "query": "claim"}])
    write_rows(dataset / "qrels.jsonl", [{"query_id": "q", "chunk_id": "10", "label": 1}])
    old = {
        "results": {
            "rrf": {
                "per_query": [
                    {
                        "query_id": "q",
                        "group_id": "g",
                        "ranking": [{"chunk_id": str(i), "label": None} for i in range(10)],
                    }
                ]
            }
        }
    }
    old_report = tmp_path / "old.json"
    old_report.write_text(json.dumps(old), encoding="utf-8")
    for split in ("train", "dev", "test"):
        (qasper / f"qasper-{split}-v0.3.json").write_text("{}", encoding="utf-8")
    protocol = build(dataset, old_report, qasper, output)
    saved = json.loads((output / "candidates.jsonl").read_text(encoding="utf-8"))
    assert protocol["candidate_recall_known"] == 0
    assert saved["positive_ids"] == ["10"]
    assert "10" not in saved["candidate_ids"]
