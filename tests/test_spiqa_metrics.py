import pytest

from research_agent.learning.spiqa_metrics import measure, paired_paper_bootstrap, summarize


def test_metrics_do_not_inject_missing_reference_and_keep_original_order_on_tie():
    row = {
        "question_id": "q",
        "paper_id": "p",
        "reference": "gold",
        "candidates": [{"figure": "a"}, {"figure": "b"}],
    }
    result = measure(row, [0.1, 0.1])
    assert result["ranking"] == ["a", "b"]
    assert result["annotated_rank"] is None
    assert summarize([result])["candidate_recall_at_5"] == 0


def test_paired_comparison_rejects_different_candidates_and_records_paper_deltas():
    row = {
        "question_id": "q",
        "paper_id": "p",
        "reference": "gold",
        "candidates": [{"figure": "other"}, {"figure": "gold"}],
    }
    before, after = measure(row, [1.0, 0.0]), measure(row, [0.0, 1.0])
    assert paired_paper_bootstrap([before], [after], samples=100)["mean_paper_difference"] > 0
    after["candidate_ids"] = ["different", "gold"]
    with pytest.raises(ValueError, match="候选"):
        paired_paper_bootstrap([before], [after], samples=100)
