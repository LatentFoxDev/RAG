from types import SimpleNamespace

import pytest

from research_agent.learning.evaluate import ranking_metrics
from scripts.trec_label_sensitivity import compare_frozen


def fixture():
    dataset = SimpleNamespace(
        chunks=[{"id": "a"}, {"id": "b"}, {"id": "c"}],
        judgments={"q": {"a": 1, "c": 0}},
        fingerprint="data",
        corpus_fingerprint="corpus",
        groups={"q": "g"},
        select=lambda split: [{"query_id": "q"}] if split == "test" else [],
    )
    row = {
        "query_id": "q",
        "group_id": "g",
        "split": "test",
        "ranking": [{"chunk_id": "b", "label": None}, {"chunk_id": "a", "label": 1}],
        "metrics": ranking_metrics([1, 0, 0], [1, 0], 2),
    }
    report = {
        "dataset_sha256": "data",
        "corpus_sha256": "corpus",
        "results": {"linear": {"k": 2, "per_query": [row]}},
    }
    return dataset, report


def test_restored_labels_change_only_recomputed_fixed_rankings():
    dataset, report = fixture()
    labels = {("q", "a"): 1, ("q", "b"): 1, ("q", "c"): 0}
    result = compare_frozen(dataset, report, labels)
    summary = result["summary"]["linear"]
    assert summary["old_common_macro"]["recall@2"] == 1
    assert summary["restored_common_macro"]["recall@2"] == 1
    assert summary["old_common_macro"]["mrr@2"] == 0.5
    assert summary["restored_common_macro"]["mrr@2"] == 1
    assert summary["judged_top_k_old"] == 1
    assert summary["judged_top_k_restored"] == 2
    assert report["results"]["linear"]["per_query"][0]["ranking"][0]["label"] is None


def test_requires_preserved_old_judgments_and_consistent_metrics():
    dataset, report = fixture()
    with pytest.raises(ValueError, match="原始已知测试判断"):
        compare_frozen(dataset, report, {("q", "a"): 1})
    report["results"]["linear"]["per_query"][0]["metrics"]["mrr@2"] = 1
    with pytest.raises(ValueError, match="原始指标"):
        compare_frozen(dataset, report, {("q", "a"): 1, ("q", "c"): 0})
