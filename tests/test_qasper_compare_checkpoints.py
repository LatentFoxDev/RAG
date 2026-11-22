import json

import pytest

from research_agent.learning.qasper_compare_checkpoints import compare
from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.learning.qasper_rerank import fingerprint


def write_run(path, model, candidate_hash="fixed", *, partial=False):
    path.mkdir()
    protocol = {
        "model": {"id": model},
        "total_queries": 1,
        "selected_queries": 1,
        "query_ids_sha256": fingerprint(["q"]),
        "partial_debug_only": partial,
    }
    (path / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
    metric = {"complete_any": True, "best_reference_fraction": 1.0}
    method = {
        "paragraph": metric,
        "highlight": metric,
        "context_budget_units_used": 10,
        "selected_ids": ["x"],
    }
    row = {
        "query_id": "q",
        "paper_id": "paper",
        "candidate_ids_sha256": candidate_hash,
        "candidate_count": 1,
        "paragraph_eligible": True,
        "highlight_eligible": True,
        "methods": {
            name: method for name in ("rrf_top8", "ce_top8", "ce_fill", "lexical_mmr", "paragraph_bundle")
        },
    }
    (path / "per-query.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (path / "summary.json").write_text(
        json.dumps(
            {
                "protocol_sha256": fingerprint(protocol),
                "questions": 1,
                "per_query_sha256": sha256_file(path / "per-query.jsonl"),
            }
        ),
        encoding="utf-8",
    )


def test_comparison_accepts_same_candidates_and_returns_zero_difference(tmp_path):
    write_run(tmp_path / "a", "pretrained")
    write_run(tmp_path / "b", "finetuned")
    result = compare(tmp_path / "a", tmp_path / "b", tmp_path / "comparison")
    assert result["questions"] == 1
    assert result["comparisons"]["paragraph_ce_top8"]["paper_macro_paired_bootstrap"]["mean_difference"] == 0


def test_comparison_rejects_changed_candidate_pool(tmp_path):
    write_run(tmp_path / "a", "pretrained")
    write_run(tmp_path / "b", "finetuned", candidate_hash="changed")
    with pytest.raises(ValueError, match="固定候选"):
        compare(tmp_path / "a", tmp_path / "b", tmp_path / "comparison")


def test_comparison_rejects_partial_debug_runs(tmp_path):
    write_run(tmp_path / "a", "pretrained", partial=True)
    write_run(tmp_path / "b", "finetuned", partial=True)
    with pytest.raises(ValueError, match="调试样本"):
        compare(tmp_path / "a", tmp_path / "b", tmp_path / "comparison")


def test_comparison_rejects_changed_result_file(tmp_path):
    write_run(tmp_path / "a", "pretrained")
    write_run(tmp_path / "b", "finetuned")
    with (tmp_path / "b" / "per-query.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="协议完整"):
        compare(tmp_path / "a", tmp_path / "b", tmp_path / "comparison")
