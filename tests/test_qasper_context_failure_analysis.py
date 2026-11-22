from research_agent.learning.qasper_context_failure_analysis import (
    first_complete_rank,
    top_evidence_annotation,
)


def test_first_complete_rank_accepts_joint_coverage_but_not_partial():
    paragraphs = {"p": "alpha beta"}
    chunks = {
        "a": dict(id="a", paragraph_id="p", text="alpha", start=0, end=5),
        "b": dict(id="b", paragraph_id="p", text="beta", start=6, end=10),
        "x": dict(id="x", paragraph_id="q", text="other", start=0, end=5),
    }
    refs = [
        dict(
            annotation_index=0,
            targets=[dict(text="alpha beta", locations=[dict(paragraph_id="p", start=0, end=10)])],
        )
    ]
    assert first_complete_rank(refs, ["x", "a", "b"], chunks, paragraphs) == 3
    assert first_complete_rank(refs, ["a", "x"], chunks, paragraphs) is None
    assert top_evidence_annotation("a", refs, chunks, paragraphs)["complete_highlights"] == []


def test_single_chunk_highlight_matches_correct_paragraph():
    paragraphs = {"p": "alpha beta", "q": "alpha beta"}
    chunks = {
        "a": dict(id="a", paragraph_id="p", text="alpha beta", start=0, end=10),
        "b": dict(id="b", paragraph_id="q", text="alpha beta", start=0, end=10),
    }
    refs = [
        dict(
            annotation_index=0,
            targets=[dict(text="alpha", locations=[dict(paragraph_id="p", start=0, end=5)])],
        )
    ]
    assert top_evidence_annotation("a", refs, chunks, paragraphs)["complete_highlights"] == ["alpha"]
    assert top_evidence_annotation("b", refs, chunks, paragraphs)["complete_highlights"] == []
