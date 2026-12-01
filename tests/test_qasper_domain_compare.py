import json

from research_agent.learning.qasper_domain_compare import compare
from research_agent.learning.qasper_hybrid_ce_study import sha256_file


def test_comparison_uses_highlight_outcomes_not_paragraph_outcomes(tmp_path):
    def result(complete):
        return {
            "context": {"complete_any": True, "best_reference_fraction": 1.0},
            "highlight": {"complete_any": complete, "best_reference_fraction": float(complete)},
            "context_budget_units_used": 50,
            "selected_ids": ["c"],
        }

    before, after = tmp_path / "before", tmp_path / "after"
    for directory, complete in ((before, False), (after, True)):
        directory.mkdir()
        row = {
            "query_id": "q",
            "paper_id": "p",
            "candidate_ids": ["c"],
            "highlight_eligible": True,
            "rrf": result(False),
            "reranked": result(complete),
        }
        path = directory / "per-query.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        report = {
            "questions": 1,
            "model": {"name": directory.name},
            "reference_candidates_sha256": "same",
            "per_query_sha256": sha256_file(path),
        }
        (directory / "summary.json").write_text(json.dumps(report), encoding="utf-8")
    summary = compare(before, after, tmp_path / "compare")
    assert summary["paragraph"]["transitions"]["both_complete"] == 1
    assert summary["highlight"]["transitions"]["improved"] == 1
