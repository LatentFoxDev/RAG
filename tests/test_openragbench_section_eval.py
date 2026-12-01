import pytest

from research_agent.learning.openragbench_section_eval import page_metrics


def test_distinct_gold_pages_and_off_section_results_are_handled():
    rows = [
        {"document_id": "x", "page_number": 4},
        {"document_id": "d", "page_number": 2},
        {"document_id": "d", "page_number": 2},
        {"document_id": "d", "page_number": 3},
    ]
    values = page_metrics(rows, "d", {2, 3, 5}, ks=(2, 4))
    assert values["hit@2"] == 1
    assert values["recall@4"] == pytest.approx(2 / 3)
    assert values["mrr@4"] == 0.5


def test_empty_gold_is_not_silently_scored():
    with pytest.raises(ValueError):
        page_metrics([], "d", set())
