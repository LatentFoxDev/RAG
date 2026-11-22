"""Citation text must be exactly recoverable from the provided source chunk."""

import pytest

from research_agent.evidence import _normalized_positions, bind_evidence, normalize


def chunk(text):
    return {"id": "c", "document_id": "d", "locator": "第 2 页", "text": text}


@pytest.mark.parametrize(
    ("source", "model_quote", "expected"),
    [
        ("前文。The first\n  line is here. 后文。", "The first line is here.", "The first\n  line is here."),
        (
            "💡引文　\t包含\r\n多种空白，结束。",
            "引文 包含 多种空白，结束。",
            "引文　\t包含\r\n多种空白，结束。",
        ),
        ("  precise citation  ", "  precise   citation  ", "precise citation"),
    ],
)
def test_quote_returns_exact_source_and_codepoint_span(source, model_quote, expected):
    matches, errors = bind_evidence([{"chunk_id": "c", "quote": model_quote}], [chunk(source)])
    assert not errors
    quote = matches[0]
    span = quote["chunk_span"]
    assert quote["quote"] == expected
    assert source[span["start"] : span["end"]] == expected
    assert span["offset_basis"] == "unicode_codepoints_0based_half_open"
    assert span["match_count"] == 1
    assert quote["locator"] == "第 2 页"


def test_repeated_quote_reports_ambiguity_and_deduplicates_normalized_matches():
    source = "重复事实有完整依据。 / 重复事实有完整依据。"
    items = [{"chunk_id": "c", "quote": "重复事实有完整依据。"}] * 2
    matches, errors = bind_evidence(items, [chunk(source)])
    assert not errors
    assert len(matches) == 1
    assert matches[0]["chunk_span"]["match_count"] == 2
    assert matches[0]["chunk_span"]["start"] == 0


def test_non_whitespace_alterations_and_wrong_chunk_are_rejected():
    matches, errors = bind_evidence(
        [
            {"chunk_id": "c", "quote": "The result was 96.5 percent."},
            {"chunk_id": "wrong", "quote": "The result was 95.6 percent."},
            {"chunk_id": "c", "quote": "short"},
            {"chunk_id": "c", "quote": "The         res"},
        ],
        [chunk("The result was 95.6 percent.")],
    )
    assert not matches
    assert len(errors) == 4


@pytest.mark.parametrize("source", [" \n\t", "a\tb\r\nc", "  甲　乙 \n丙 ", "💡 a  b\n  c"])
def test_mapping_matches_existing_normalization(source):
    normalized, positions = _normalized_positions(source)
    assert normalized == normalize(source)
    assert len(normalized) == len(positions)
    for char, (start, end) in zip(normalized, positions, strict=True):
        assert (source[start:end].isspace() and char == " ") or source[start:end] == char
