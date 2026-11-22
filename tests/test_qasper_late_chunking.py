import pytest

from research_agent.learning.qasper_late_chunking import (
    Encoder,
    context_window,
    prepare_paper,
    rrf,
    token_spans,
)


def test_token_spans_cover_overlap_at_both_chunk_boundaries():
    offsets = [(0, 3), (4, 8), (9, 12), (13, 16)]
    chunks = [
        dict(id="a", absolute_start=2, absolute_end=10),
        dict(id="b", absolute_start=9, absolute_end=16),
    ]
    assert token_spans(offsets, chunks) == {"a": (0, 3), "b": (2, 4)}
    with pytest.raises(ValueError, match="无法映射"):
        token_spans(offsets, [dict(id="x", absolute_start=20, absolute_end=21)])


@pytest.mark.parametrize("first,last,total", [(0, 2, 20), (7, 15, 20), (18, 20, 20), (3, 8, 8)])
def test_context_window_always_contains_entire_chunk(first, last, total):
    a, b = context_window(first, last, total, 8, 4)
    assert a <= first < last <= b <= total
    assert b - a <= 8


def test_oversized_chunk_rejected_instead_of_truncated():
    with pytest.raises(ValueError, match="拒绝截断"):
        context_window(2, 11, 20, 8, 4)


def test_paper_mapping_preserves_unicode_overlap_and_separators():
    paper = dict(full_text=[dict(paragraphs=["中文abc", "abcdefgh"])])
    chunks = [
        dict(id="a", paragraph_id="p:s0:p0", start=1, end=4, text="文ab"),
        dict(id="b", paragraph_id="p:s0:p1", start=2, end=6, text="cdef"),
    ]
    text, mapped = prepare_paper("p", paper, chunks)
    assert text == "中文abc\n\nabcdefgh"
    for chunk in mapped:
        assert text[chunk["absolute_start"] : chunk["absolute_end"]] == chunk["text"]
    chunks[0]["text"] = "wrong"
    with pytest.raises(ValueError, match="原文位置"):
        prepare_paper("p", paper, chunks)


def test_rrf_uses_rank_union_and_rejects_duplicates():
    assert rrf(["a", "b"], ["c", "b"]) == ["b", "a", "c"]
    with pytest.raises(ValueError, match="重复"):
        rrf(["a", "a"], [])


def test_independent_and_contextual_pool_exact_same_chunk_tokens():
    class Tokenizer:
        def __call__(self, text, **kwargs):
            return {
                "input_ids": list(range(len(text))),
                "offset_mapping": [(i, i + 1) for i in range(len(text))],
            }

    encoder = Encoder.__new__(Encoder)
    encoder.tokenizer = Tokenizer()
    encoder.capacity = 6
    encoder.prefix_doc = [100]
    inputs = []

    def collect(jobs, prefix):
        inputs.append([ids for ids, _ in jobs])
        return {key: ids[start:end] for ids, spans in jobs for key, start, end in spans}

    encoder.encode_batch = collect
    chunks = [dict(id="a", absolute_start=1, absolute_end=4), dict(id="b", absolute_start=6, absolute_end=9)]
    independent, contextual = encoder.documents("abcdefghij", chunks)
    assert independent == contextual == {"a": [1, 2, 3], "b": [6, 7, 8]}
    assert all(len(ids) == 6 for ids in inputs[1])
