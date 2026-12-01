"""Checks for paired, post-hoc precision relevance evaluation."""

import json
from argparse import Namespace
from copy import deepcopy

import pytest

from research_agent.learning import scientific_precision_diagnostic_v2 as precision
from research_agent.learning import scientific_precision_relevance_v2 as relevance
from research_agent.learning.scientific_precision_relevance_v2 import compare_one, summarize_records


def record_fixture():
    candidates = [{"id": f"p{i}", "nf4_score": float(40 - i)} for i in range(40)]
    plan = {"query_id": 10, "query": "a question", "candidates": candidates}
    nf4 = [r["nf4_score"] for r in candidates]
    bf16 = [float(i) for i in range(40)]
    saved = {
        "query_id": 10,
        "candidate_ids": [r["id"] for r in candidates],
        "nf4_scores": nf4,
        "bf16_scores": bf16,
        "ranking_nf4_20": precision.sorted_by_qwen(candidates, nf4),
        "ranking_bf16_20": precision.sorted_by_qwen(candidates, bf16),
        "nf4_ties": precision.score_statistics(nf4),
        "bf16_ties": precision.score_statistics(bf16),
    }
    query = {"query_id": 10, "query": "a question", "gold": {"p0": 2, "p39": 1}, "source_documents": ["doc"]}
    return plan, saved, query


def test_same_candidates_use_existing_graded_metrics_and_reject_mismatch():
    plan, saved, query = record_fixture()
    result = compare_one(plan, saved, query)
    assert result["metrics"]["nf4"]["hit@5"] == 1
    assert result["metrics"]["bf16"]["hit@5"] == 1
    assert result["metrics"]["nf4"]["recall@20"] == pytest.approx(0.5)
    assert result["metrics"]["bf16"]["recall@20"] == pytest.approx(0.5)
    assert result["metrics"]["bf16"]["ndcg@5"] < result["metrics"]["nf4"]["ndcg@5"]
    invalid = deepcopy(saved)
    invalid["candidate_ids"][0] = "other"
    with pytest.raises(ValueError):
        compare_one(plan, invalid, query)
    invalid_query = {**query, "query": "other question"}
    with pytest.raises(ValueError):
        compare_one(plan, saved, invalid_query)


def test_paired_bootstrap_is_deterministic_and_checks_duplicates():
    plan, saved, query = record_fixture()
    first = compare_one(plan, saved, query)
    second = deepcopy(first)
    second["query_id"] = 11
    data = [first, second]
    summary = summarize_records(data, seed=7, samples=50)
    assert summary == summarize_records(data, seed=7, samples=50)
    assert summary["ndcg@5"]["worsened_questions"] == 2
    assert summary["recall@20"]["difference_bf16_minus_nf4"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        summarize_records([first, first], seed=7, samples=50)


def test_complete_posthoc_evaluation_writes_48_paired_records(tmp_path, monkeypatch):
    source, output, evaluation = (tmp_path / name for name in ("source", "scores", "evaluation"))
    source.mkdir()
    output.mkdir()
    plan0, saved0, query0 = record_fixture()
    plan = [{**plan0, "query_id": i, "query": f"q{i}"} for i in range(48)]
    qrels = [{**query0, "query_id": i, "query": f"q{i}"} for i in range(215)]
    (source / "queries.json").write_text(json.dumps(qrels), encoding="utf-8")
    for name in ("protocol.json", "plan.json", "nf4-repro.json"):
        (output / name).write_text("{}", encoding="utf-8")
    for shard in range(2):
        rows = [{**saved0, "query_id": i} for i in range(48) if i % 2 == shard]
        (output / f"bf16-scores-{shard}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    monkeypatch.setattr(relevance, "check", lambda args: ({"script_sha256": "fixture"}, plan))
    monkeypatch.setattr(relevance, "validate_recheck", lambda root, p: None)
    args = Namespace(source=source, output=output, evaluation=evaluation, shards=2)
    relevance.run(args)
    summary = json.loads((evaluation / "summary.json").read_text(encoding="utf-8"))
    assert summary["questions"] == 48
    assert summary["metrics"]["recall@20"]["difference_bf16_minus_nf4"] == 0
    assert len((evaluation / "per-query.jsonl").read_text(encoding="utf-8").splitlines()) == 48
    with pytest.raises(FileExistsError):
        relevance.run(args)
