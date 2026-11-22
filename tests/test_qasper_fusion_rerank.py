import pytest

from research_agent.learning.qasper_fusion_rerank import rank_subsets


def test_each_candidate_pool_is_reranked_without_adding_union_members():
    pools = {"a": ["a", "b"], "b": ["b", "c"]}
    assert rank_subsets(pools, {"a": 0.1, "b": 0.9, "c": 0.8}) == {"a": ["b", "a"], "b": ["b", "c"]}


def test_score_ties_are_deterministic_and_empty_pools_work():
    assert rank_subsets({"a": ["b", "a"], "empty": []}, {"a": 1.0, "b": 1.0}) == {
        "a": ["a", "b"],
        "empty": [],
    }
    assert rank_subsets({"empty": []}, {}) == {"empty": []}


@pytest.mark.parametrize(
    "pools,scores", [({"a": ["a", "a"]}, {"a": 1.0}), ({"a": ["a"]}, {}), ({"a": ["a"]}, {"a": float("nan")})]
)
def test_invalid_candidate_or_score_is_rejected(pools, scores):
    with pytest.raises(ValueError):
        rank_subsets(pools, scores)
