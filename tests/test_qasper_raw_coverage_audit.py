import pytest

from research_agent.learning.qasper_raw_coverage_audit import (
    fully_covered,
    occurrences,
    raw_scores,
    rebuild_raw_references,
)


def test_occurrences_preserve_offsets_with_repeated_whitespace():
    text = "Alpha  \nBeta and Alpha Beta"
    matches = occurrences(text, "Alpha Beta")
    assert [" ".join(text[a:b].split()) for a, b in matches] == ["Alpha Beta", "Alpha Beta"]
    assert len(matches) == 2


def test_disjoint_chunks_cover_only_if_missing_characters_are_whitespace():
    text = "Hello   world"
    assert fully_covered(text, [(0, 5), (8, 13)])
    assert not fully_covered(text, [(0, 4), (8, 13)])
    with pytest.raises(ValueError):
        fully_covered(text, [(0, 99)])


def test_raw_annotations_support_alternatives_and_require_both_pieces():
    paper = {"full_text": [{"paragraphs": ["Alpha claim.", "Second part.", "Alpha claim."]}]}
    qa = {
        "answers": [
            {
                "answer": {
                    "unanswerable": False,
                    "evidence": ["Alpha claim.", "Second part."],
                    "highlighted_evidence": ["Alpha", "part."],
                }
            }
        ]
    }
    paragraphs, refs, disagreement = rebuild_raw_references("p", paper, qa)
    assert not disagreement
    chunks = [
        {"paragraph_id": "p:s0:p2", "start": 0, "end": 12, "text": "Alpha claim."},
        {"paragraph_id": "p:s0:p1", "start": 0, "end": 12, "text": "Second part."},
    ]
    score = raw_scores(paragraphs, refs, chunks)
    assert score == {
        "paragraph_complete": True,
        "best_reference_fraction": 1.0,
        "highlight_eligible": True,
        "highlight_complete": True,
    }
    assert raw_scores(paragraphs, refs, chunks[:1])["paragraph_complete"] is False
