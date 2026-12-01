"""Focused checks for the offline reranker placement experiment."""

import math

import pytest

from research_agent.learning.multimodal_rerank_ablation import combine, ranked_metrics, rerank_prefix


def test_metrics_use_graded_qrels_and_reject_duplicate_pages():
    gold = {"p1": 2, "p2": 1}
    result = ranked_metrics(["p2", "unjudged", "p1"], gold, 3)
    ideal = 3 + 1 / math.log2(3)
    assert result["ndcg"] == pytest.approx((1 + 3 / math.log2(4)) / ideal)
    assert result["recall"] == 1
    assert result["mrr"] == 1
    with pytest.raises(ValueError, match="重复"):
        ranked_metrics(["p1", "p1"], gold, 2)


def test_visual_reranking_preserves_the_unscored_tail_and_tie_order():
    pages = [{"id": value} for value in "abcde"]
    assert [x["id"] for x in rerank_prefix(pages, [0.1, 0.8, 0.8], 3)] == list("bcade")
    assert [x["id"] for x in pages] == list("abcde")
    with pytest.raises(ValueError):
        rerank_prefix(pages, [0.1], 3)
    with pytest.raises(ValueError):
        rerank_prefix(pages, [0.1, float("nan"), 0.2], 3)


def test_fusion_only_combines_matching_pages_and_keeps_one_vote_per_route():
    pages = [
        {
            "id": f"doc:p{i}",
            "document_id": "doc",
            "page_number": i,
            "title": "paper",
            "locator": f"第 {i} 页",
            "text": "page",
        }
        for i in (1, 2, 3)
    ]
    chunks = [
        {
            "id": "c1",
            "document_id": "doc",
            "title": "paper",
            "text": "first",
            "locator": "第 1 页 · 字符 1–5",
        },
        {
            "id": "c2",
            "document_id": "doc",
            "title": "paper",
            "text": "second",
            "locator": "第 1 页 · 字符 6–11",
        },
        {
            "id": "c3",
            "document_id": "doc",
            "title": "paper",
            "text": "other",
            "locator": "第 2 页 · 字符 1–5",
        },
    ]
    result = combine(chunks, pages, [{"id": "doc:p1"}, {"id": "doc:p3"}])
    assert [row["id"] for row in result] == ["doc:p1", "doc:p2", "doc:p3"]
    assert result[0]["ranks"] == {"text": 1, "visual": 1}
    assert result[0]["quote"] == "first"
    assert result[1]["ranks"] == {"text": 2}
    assert result[2]["ranks"] == {"visual": 2}
