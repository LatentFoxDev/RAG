import json

import pytest

from research_agent.learning.qasper_diagnose import digest, run_diagnostic
from research_agent.learning.qasper_highlights import (
    audit_highlights,
    highlight_coverage,
    highlight_references,
    occurrences,
    span_is_covered,
)
from research_agent.learning.qasper_rerank import run_comparison


def test_whitespace_normalized_offsets_preserve_unicode_source():
    text = "背景🧪  alpha\n\t beta！ 尾部 alpha beta！"
    locations = occurrences(text, "alpha beta！")
    assert len(locations) == 2
    assert [" ".join(text[a:b].split()) for a, b in locations] == ["alpha beta！"] * 2
    assert occurrences(text, "Alpha beta！") == []


def test_sentence_can_be_retained_without_whole_paragraph():
    paragraphs = {"p": "Background. Key evidence. Other details."}
    qa = dict(answers=[dict(answer=dict(highlighted_evidence=["Key evidence."]))])
    refs, _ = highlight_references(qa, [dict(annotation_index=0, paragraph_alternatives=[["p"]])], paragraphs)
    chunk = dict(paragraph_id="p", start=12, end=25)
    assert highlight_coverage(refs, [chunk], paragraphs)["complete_any"]
    assert not highlight_coverage(refs, [{**chunk, "end": 20}], paragraphs)["complete_any"]


def test_missing_highlight_invalidates_whole_reference_not_just_missing_sentence():
    paragraphs = {"p": "Evidence."}
    qa = dict(answers=[dict(answer=dict(highlighted_evidence=["Evidence.", "Missing."]))])
    refs, audit = highlight_references(
        qa, [dict(annotation_index=0, paragraph_alternatives=[["p"]])], paragraphs
    )
    assert refs == []
    assert audit[0]["reason"] == "highlight_mapping_failed"


def test_split_sentence_requires_union_and_no_nonwhitespace_gap():
    loc = dict(paragraph_id="p", start=0, end=8)
    chunks = [dict(paragraph_id="p", start=0, end=3), dict(paragraph_id="p", start=5, end=8)]
    assert span_is_covered(loc, chunks, "abc  def")
    assert not span_is_covered(loc, chunks, "abcXXdef")
    assert not span_is_covered(loc, [{**c, "paragraph_id": "another"} for c in chunks], "abc  def")


def test_alternative_highlight_sets_are_not_unioned():
    paragraphs = {"p": "First. Second."}
    qa = dict(answers=[dict(answer=dict(highlighted_evidence=[text])) for text in ("First.", "Second.")])
    refs, _ = highlight_references(
        qa, [dict(annotation_index=i, paragraph_alternatives=[["p"]]) for i in range(2)], paragraphs
    )
    result = highlight_coverage(refs, [dict(paragraph_id="p", start=7, end=14)], paragraphs)
    assert result["complete_any"]
    assert [r["complete"] for r in result["references"]] == [False, True]


def test_highlight_audit_reuses_frozen_scores_and_never_overwrites(tmp_path):
    class Tokenizer:
        identity = {"test_only": True}
        count = staticmethod(len)

        def annotate(self, chunk):
            chunk.update(embedding_would_truncate=False, embedding_visible_end=chunk["end"])

    paragraph = "alpha evidence."
    data = {
        "p": dict(
            title="Paper",
            full_text=[dict(section_name="Results", paragraphs=[paragraph])],
            qas=[
                dict(
                    question_id="q",
                    question="alpha",
                    answers=[
                        dict(
                            answer=dict(
                                unanswerable=False,
                                evidence=[paragraph],
                                highlighted_evidence=["alpha evidence."],
                            )
                        )
                    ],
                )
            ],
        )
    }
    source, bundle, run = (tmp_path / name for name in ("source", "bundle", "run"))
    source.mkdir()
    raw = json.dumps(data).encode()
    (source / "qasper-dev-v0.3.json").write_bytes(raw)
    (source / "manifest.json").write_text(json.dumps({"splits": {"dev": {"sha256": digest(raw)}}}))
    run_diagnostic(source, bundle, Tokenizer())
    run_comparison(
        bundle,
        source,
        run,
        Tokenizer(),
        lambda q, chunks: [{**c, "score": 1.0} for c in chunks],
        {"mock": True},
    )
    output = run / "highlights.json"
    result = audit_highlights(bundle, source, run, output)
    assert result["primary_questions"] == 1
    assert result["methods"]["cross_encoder"]["complete_context_count"] == 1
    with pytest.raises(FileExistsError):
        audit_highlights(bundle, source, run, output)
