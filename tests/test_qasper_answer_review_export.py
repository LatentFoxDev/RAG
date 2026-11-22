import json

import pytest

from research_agent.learning.qasper_answer_review_export import export
from research_agent.learning.qasper_diagnose import digest


def put(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_review_export_hides_labels_and_judgments_and_rejects_changed_evidence(tmp_path):
    evaluation, retrieval = tmp_path / "eval", tmp_path / "retrieval"
    evaluation.mkdir()
    retrieval.mkdir()
    selected = [{"id": "c", "text": "original evidence"}]
    answer = {
        "answer": "answer",
        "citations": [],
        "insufficient_evidence": False,
        "all_citations_valid": False,
    }
    prepared = [
        {"query_id": "q", "arms": {"independent": {"selected": selected}, "fusion": {"selected": selected}}}
    ]
    put(retrieval / "prepared.json", prepared)
    put(retrieval / "summary.json", {"prepared_sha256": digest((retrieval / "prepared.json").read_bytes())})
    row = {
        "query_id": "q",
        "paper_id": "p",
        "question": "why?",
        "reference_answers": ["ref"],
        "arms": {"independent": {"answer": answer, "model_judgment": "HIDDEN"}, "fusion": {"answer": answer}},
    }
    put(evaluation / "per-question.json", [row])
    blind = [
        {
            "query_id": "q",
            "paper_id": "p",
            "question": "why?",
            "reference_answers": ["ref"],
            "alternatives": [
                {"label": "A", "answer": answer, "selected": selected},
                {"label": "B", "answer": answer, "selected": selected},
            ],
        }
    ]
    put(evaluation / "human-review-blinded.json", blind)
    put(
        evaluation / "human-review-map.json",
        [
            {"query_id": "q", "label": "A", "arm": "fusion"},
            {"query_id": "q", "label": "B", "arm": "independent"},
        ],
    )
    put(
        evaluation / "summary.json",
        {
            "questions": 1,
            "per_question_sha256": digest((evaluation / "per-question.json").read_bytes()),
            "retrieval_sha256": digest((retrieval / "summary.json").read_bytes()),
        },
    )
    output = tmp_path / "out"
    assert export(evaluation, retrieval, output)["questions"] == 1
    text = (output / "human-review-blinded.md").read_text(encoding="utf-8")
    assert "回答 A" in text and "回答 B" in text and "original evidence" in text
    assert "fusion" not in text and "independent" not in text and "HIDDEN" not in text
    blind[0]["alternatives"][0]["selected"][0]["text"] = "changed"
    put(evaluation / "human-review-blinded.json", blind)
    with pytest.raises(ValueError, match="冻结结果"):
        export(evaluation, retrieval, tmp_path / "bad")
