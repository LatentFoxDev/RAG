import json

import pytest

from research_agent.learning.qasper_candidate_review_export import export
from research_agent.learning.qasper_diagnose import digest


def put(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def test_review_contains_both_unjudged_candidates_and_checks_snapshot(tmp_path):
    analysis, retrieval = tmp_path / "analysis", tmp_path / "retrieval"
    analysis.mkdir()
    retrieval.mkdir()
    selected = [{"id": "shared", "text": "shared evidence"}]
    source = {
        "query_id": "q",
        "paper_id": "p",
        "question": "why?",
        "arms": {
            "independent": {"candidate_ids": ["a", "shared"], "selected": selected},
            "fusion": {"candidate_ids": ["b", "shared"], "selected": selected},
        },
    }
    put(retrieval / "prepared.json", [source])
    put(retrieval / "summary.json", {"prepared_sha256": digest((retrieval / "prepared.json").read_bytes())})

    def candidate(cid):
        return dict(
            chunk_id=cid,
            retrieval_rank=1,
            rerank_rank=9,
            rerank_score=0.1,
            section="S",
            text="unknown evidence",
            annotation_overlap={"category": "no_mapped_highlight_overlap_unjudged"},
        )

    row = dict(
        query_id="q",
        paper_id="p",
        question="why?",
        reference_answers=["answer"],
        only_counts={"independent": 1, "fusion": 1},
        shared_count=1,
        annotated_highlights=[],
        exclusive_candidates={"independent": [candidate("a")], "fusion": [candidate("b")]},
    )
    put(analysis / "per-question.json", [row])
    put(
        analysis / "summary.json",
        {
            "per_question_sha256": digest((analysis / "per-question.json").read_bytes()),
            "retrieval_summary_sha256": digest((retrieval / "summary.json").read_bytes()),
            "questions": 1,
            "differing_candidate_questions": 1,
            "exclusive_candidates": {"independent": 1, "fusion": 1},
        },
    )
    out = tmp_path / "out"
    assert export(analysis, retrieval, out)["candidates"] == 2
    text = (out / "candidate-review.md").read_text(encoding="utf-8")
    assert "`a`" in text and "`b`" in text and "相关性待核实" in text
    assert "shared evidence" in text
    source["arms"]["fusion"]["candidate_ids"] = ["other", "shared"]
    put(retrieval / "prepared.json", [source])
    with pytest.raises(ValueError, match="身份不匹配"):
        export(analysis, retrieval, tmp_path / "bad")
