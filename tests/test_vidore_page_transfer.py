import math

import pytest

from research_agent.learning.vidore_page_transfer import compare, measure, write_run


def test_graded_ndcg_counts_missing_relevant_pages_in_ideal_denominator():
    row = {
        "query_id": 3,
        "gold": {"a": 2, "outside": 2},
        "candidates": [{"id": page, "document_id": "doc"} for page in ("a", "b", "c", "d", "e")],
    }
    measured = measure(row, [5.0, 4.0, 3.0, 2.0, 1.0])
    assert measured["hit_at_1"] == 1
    assert measured["recall_at_5"] == 0.5
    assert measured["ndcg_at_5"] == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert measured["ndcg_at_5"] < 1


def test_page_ranking_rejects_non_finite_and_incomplete_scores():
    row = {"query_id": 1, "gold": {"a": 1}, "candidates": [{"id": "a", "document_id": "doc"}]}
    with pytest.raises(ValueError, match="分数"):
        measure(row, [float("nan")])
    with pytest.raises(ValueError, match="分数"):
        measure(row, [])


def test_page_comparison_checks_identity_and_reports_paired_changes(tmp_path):
    row = {
        "query_id": 1,
        "gold": {"a": 1},
        "candidates": [{"id": "a", "document_id": "doc"}, {"id": "b", "document_id": "doc"}],
    }
    before, after = tmp_path / "before", tmp_path / "after"
    write_run(before, {"input": "same"}, [measure(row, [0.0, 1.0])], 0.0)
    write_run(after, {"input": "same"}, [measure(row, [1.0, 0.0])], 0.0)
    result = compare(before, after, tmp_path / "comparison")
    assert result["delta"]["hit_at_1"] == 1
    assert result["delta"]["recall_at_5"] == 0
    wrong = tmp_path / "wrong"
    write_run(wrong, {"input": "other"}, [measure(row, [1.0, 0.0])], 0.0)
    with pytest.raises(ValueError, match="集合"):
        compare(before, wrong, tmp_path / "invalid")
