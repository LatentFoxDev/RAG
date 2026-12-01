import math

import pytest

from research_agent.learning.standard_ranking_metrics import deduplicated_paragraph_ranking, ranking_metrics


def test_binary_rank_metrics_and_deduplication():
    chunks = {
        "a1": {"paragraph_id": "a"},
        "a2": {"paragraph_id": "a"},
        "b1": {"paragraph_id": "b"},
        "c1": {"paragraph_id": "c"},
    }
    ranked = deduplicated_paragraph_ranking(["a1", "a2", "b1", "c1"], chunks)
    assert ranked == ["a", "b", "c"]
    metrics = ranking_metrics(ranked, {"b", "c"}, ks=(1, 2, 3))
    assert metrics["hit@1"] == 0
    assert metrics["recall@2"] == 0.5
    assert metrics["mrr@3"] == 0.5
    assert metrics["ndcg@3"] == pytest.approx((1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3)))


def test_empty_relevance_or_duplicate_ranking_is_an_error():
    with pytest.raises(ValueError):
        ranking_metrics(["x"], set())
    with pytest.raises(ValueError):
        ranking_metrics(["x", "x"], {"x"})
