import json
import math

import pytest

from research_agent.learning.openragbench_report import (
    aggregate,
    dedup_document_ranking,
    percentile,
    single_relevant_metrics,
)


def test_document_ranking_deduplicates_pages_before_scoring():
    ranking = dedup_document_ranking(
        [{"document_id": "a"}, {"document_id": "a"}, {"document_id": "b"}, {"document_id": "gold"}]
    )
    assert ranking == ["a", "b", "gold"]
    result = single_relevant_metrics(ranking, "gold")
    assert result["rank"] == 3
    assert result["hit@1"] == 0
    assert result["recall@5"] == result["hit@5"] == 1
    assert result["mrr@10"] == pytest.approx(1 / 3)
    assert result["ndcg@10"] == pytest.approx(1 / math.log2(4))


def test_missing_gold_and_latency_percentile():
    assert single_relevant_metrics(["a"], "gold")["mrr@10"] == 0
    assert percentile([10, 20], 0.5) == 15
    assert percentile([], 0.95) is None


def test_report_keeps_actual_ui_window_and_matched_rerank_candidates(tmp_path):
    def write(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding="utf-8")

    sample = {
        "documents": [{"document_id": "gold"}, {"document_id": "other"}],
        "queries": [{"query_id": "q1", "document_id": "gold", "group": "text", "source": "text"}],
    }
    write(tmp_path / "sample.json", sample)
    write(tmp_path / "workbench-setup.json", {"document_ids": {"gold": "d0", "other": "d1"}})
    write(
        tmp_path / "unified-results/q1.json",
        {
            "status_code": 200,
            "seconds": 2.0,
            "body": {
                "results": [
                    {"document_id": "d1", "retrieval_rank": 2},
                    {"document_id": "d0", "retrieval_rank": 1},
                ],
                "trace": {
                    "multimodal_rerank": {"status": "completed"},
                    "text_rerank": {"status": "completed"},
                    "multi_round": {"stop_reason": "covered"},
                    "visual_used": True,
                },
            },
        },
    )
    write(
        tmp_path / "chat-results/q1.json",
        {
            "status_code": 200,
            "seconds": 1.0,
            "body": {"citations": [], "verification": {"status": "supported"}},
            "capture": {
                "sources": [{"id": "c", "document_id": "clone0", "neural_model": "bge"}],
                "calls": [],
            },
            "document_ids": {"d0": "clone0", "d1": "clone1"},
        },
    )
    write(tmp_path / "ragas-results-6000/q1.json", {"scores": {"context_recall": {"value": 1.0}}})
    result = aggregate(tmp_path)
    assert result["completed_unified"] == result["completed_chat"] == result["completed_ragas"] == 1
    row = result["per_query"][0]
    assert row["unified_before_qwen"]["rank"] == 1
    assert row["unified_after_qwen"]["rank"] == 2
    assert row["ui_visible_hit_at_8_pages"] == 1
    assert result["paired_qwen_delta_ndcg10"]["difference"] == pytest.approx(1 / math.log2(3) - 1)
