import pytest

from scripts.probe_qwen_vl_vidore import SAMPLE_SIZE, choose_queries


def test_pilot_sampling_is_fixed_and_does_not_use_relevance_labels():
    rows = [
        {
            "query_id": number,
            "content_types": ["Chart"],
            "gold": {"1": 2},
            "rankings_top10": {"hybrid": ["1", "2", "3", "4", "5"]},
        }
        for number in range(12)
    ]
    selected = [row["query_id"] for row in choose_queries(rows)]
    for row in rows:
        row["gold"] = {"different": 1}
    assert len(selected) == SAMPLE_SIZE
    assert selected == [row["query_id"] for row in choose_queries(rows)]


def test_pilot_rejects_insufficient_visual_queries():
    with pytest.raises(ValueError, match="问题数量不足"):
        choose_queries([{"content_types": ["Text"], "rankings_top10": {"hybrid": ["1"]}}])
