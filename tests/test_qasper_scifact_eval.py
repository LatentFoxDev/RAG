import json
import math

import pytest

from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_scifact_eval import compare, measure, summary


def test_scifact_metrics_count_missed_relevant_document_in_denominator():
    row = {"query_id": "q", "group_id": "g", "candidate_ids": ["a", "b"], "positive_ids": ["a", "outside"]}
    result = measure(row, [1.0, 0.0])
    assert result["recall_at_10"] == 0.5
    assert result["mrr_at_10"] == 1
    assert result["ndcg_at_10"] == pytest.approx(1 / (1 + 1 / math.log2(3)))
    assert summary([result])["queries"] == 1


def test_scifact_rejects_nonfinite_or_wrong_number_of_scores():
    row = {"query_id": "q", "group_id": "g", "candidate_ids": ["a"], "positive_ids": ["a"]}
    with pytest.raises(ValueError, match="分数"):
        measure(row, [float("nan")])
    with pytest.raises(ValueError, match="分数"):
        measure(row, [])


def test_ranked_relevance_beyond_ten_is_not_counted_at_ten():
    ids = [str(i) for i in range(12)]
    row = {"query_id": "q", "group_id": "g", "candidate_ids": ids, "positive_ids": ["11"]}
    result = measure(row, [-float(i) for i in range(12)])
    assert result["ndcg_at_10"] == 0
    assert result["mrr_at_10"] == 0
    assert result["recall_at_10"] == 0


def test_external_comparison_uses_matching_candidates_and_grouped_differences(tmp_path):
    base_row = {"query_id": "q", "group_id": "g", "candidate_ids": ["a", "b"], "positive_ids": ["a"]}
    for name, scores in (("base", [0.0, 1.0]), ("new", [1.0, 0.0])):
        root = tmp_path / name
        root.mkdir()
        row = measure(base_row, scores)
        path = root / "per-query.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        info = {
            "scope": "fixture",
            "model": {"path": name},
            "per_query_sha256": sha256_file(path),
            "reference_sha256": "same",
            "reranked": summary([row]),
        }
        (root / "summary.json").write_text(json.dumps(info), encoding="utf-8")
    result = compare(tmp_path / "base", tmp_path / "new", tmp_path / "result")
    assert result["comparisons"]["mrr_at_10"]["mean_group_difference"] == 0.5
    assert result["comparisons"]["recall_at_10"]["mean_group_difference"] == 0
