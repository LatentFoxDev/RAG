import math

import pytest

from research_agent.learning.qasper_hybrid_ce_study import fill_ranked, fixed_hybrid, score_ranking
from research_agent.learning.qasper_late_chunking import rrf


def test_frozen_candidates_reproduce_rrf_and_reject_cross_paper():
    corpus = {"a": {"document_id": "p"}, "b": {"document_id": "p"}, "c": {"document_id": "other"}}
    query = {"query_id": "q", "paper_id": "p", "candidates": [{"chunk_id": "a"}]}
    reference = {
        "query_id": "q",
        "paper_id": "p",
        "rankings": {"minilm": ["b"], "rrf_minilm": rrf(["a"], ["b"])},
    }
    assert fixed_hybrid(query, reference, corpus) == rrf(["a"], ["b"])
    reference["rankings"]["minilm"] = ["c"]
    with pytest.raises(ValueError, match="跨论文"):
        fixed_hybrid(query, reference, corpus)


def test_frozen_candidates_reject_tampered_rank_and_duplicate():
    corpus = {"a": {"document_id": "p"}, "b": {"document_id": "p"}}
    query = {"query_id": "q", "paper_id": "p", "candidates": [{"chunk_id": "a"}]}
    reference = {"query_id": "q", "paper_id": "p", "rankings": {"minilm": ["b"], "rrf_minilm": ["b", "a"]}}
    with pytest.raises(ValueError, match="RRF"):
        fixed_hybrid(query, reference, corpus)
    reference["rankings"]["minilm"] = ["a", "a"]
    with pytest.raises(ValueError, match="重复"):
        fixed_hybrid(query, reference, corpus)


def test_fill_control_continues_after_nonfitting_candidates():
    chunks = [
        {"id": "large", "title": "", "text": "x" * 100},
        {"id": "small1", "title": "", "text": "a"},
        {"id": "small2", "title": "", "text": "b"},
        {"id": "small3", "title": "", "text": "c"},
    ]
    result = fill_ranked(chunks, budget=40, top_k=2, counter=len)
    assert result["selected_ids"] == ["small1", "small2"]
    assert result["skipped"] == ["large"]
    assert result["context_budget_units_used"] <= 40


def test_scores_are_finite_and_tie_break_deterministically():
    assert [r["chunk_id"] for r in score_ranking(["b", "a"], [0.4, 0.4])] == ["a", "b"]
    with pytest.raises(ValueError, match="有限"):
        score_ranking(["a"], [math.nan])
    with pytest.raises(ValueError, match="不一致"):
        score_ranking(["a", "a"], [0.1, 0.2])
