import math

import pytest

from research_agent.learning.vidore_multimodal_eval import evaluate_ranked, rrf_ranking


def test_graded_ndcg_recall_and_complete_coverage_use_the_entire_qrels():
    gold = {"relevant_a": 1, "relevant_b": 2, "missed": 1}
    result = evaluate_ranked(["relevant_a", "relevant_b", "unjudged"], gold, 3)
    expected_dcg = 1 + 3 / math.log2(3)
    ideal_dcg = 3 + 1 / math.log2(3) + 1 / math.log2(4)
    assert result["hit"] == 1
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["all_judged"] == 0
    assert result["ndcg"] == pytest.approx(expected_dcg / ideal_dcg)


def test_rank_fusion_combines_channels_and_has_stable_ties():
    result = rrf_ranking([["a", "b"], ["c", "b"]])
    assert result == ["b", "a", "c"]
