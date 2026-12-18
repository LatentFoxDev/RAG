import hashlib
from types import SimpleNamespace

import pytest

from research_agent.schemas import VisualAnswerReviewOutput
from scripts import train_local_vlm
from scripts.local_vlm_retrieved_passages import (
    full_retrieved_passages,
    original_passages,
    paragraph_locations,
    printed_text,
)
from scripts.predict_local_vlm_extractive_reader import no_evidence, validate_reader_input
from scripts.score_local_vlm_fusion_predictions import score
from scripts.train_local_vlm_extractive_reader import bound_answer, encode_source, prepare, supervision
from scripts.train_local_vlm_polar_choice import CHOICES, prompt_tokens


def test_exposing_retrieved_text_preserves_original_window_and_page():
    quote = "The experimental response contains three categories."
    corpus = {
        "id": "c1",
        "document_id": "doc",
        "locator": "第 2 页 · 字符 0–54",
        "text": "ABC " + quote,
        "section_path": ["Results"],
    }

    def get(project_id, kind, reference):
        assert (project_id, kind, reference) == ("project", "chunk", "c1")
        return corpus

    store = SimpleNamespace(get=get)
    excerpt = {
        "chunk_id": "c1",
        "locator": corpus["locator"],
        "quote": quote,
        "text_window_start": 4,
        "section_path": ["Results"],
    }
    source = {
        "source_id": "P1",
        "kind": "page_image",
        "document_id": "doc",
        "title": "fixture",
        "page_number": 2,
        "text": "",
        "text_evidence": [excerpt],
        "pdf_sha256": "a" * 64,
    }
    payload = {"question": "How many categories are in the experimental response?", "sources": [source]}
    enriched = original_passages(payload, store, "project")["sources"]
    assert [s["source_id"] for s in enriched] == ["T1", "P1"]
    assert (enriched[0]["text"], enriched[0]["text_window_start"], enriched[0]["page_number"]) == (
        quote,
        4,
        2,
    )
    assert enriched[1]["text_evidence"] == [] and payload["sources"][0]["text_evidence"] == [excerpt]
    original = {
        "target": {"status": "answerable", "claims": [{"references": [{"source_id": "T1"}]}]},
        "payload": {
            "sources": [
                {
                    "kind": "chunk",
                    "source_id": "T1",
                    "text": quote,
                    "paragraph_sha256": hashlib.sha256(quote.encode()).hexdigest(),
                }
            ]
        }
    }
    assert paragraph_locations(original, [source])[0]["locations"] == [
        {"source_id": "P1", "page": 2, "field": "passage.0"}
    ]
    assert paragraph_locations(original, enriched)[0]["locations"] == [
        {"source_id": "T1", "page": 2, "field": "text"}
    ]
    assert paragraph_locations({**original, "target": {"status": "insufficient", "claims": []}}, enriched) == []
    excerpt["text_window_start"] = 0
    with pytest.raises(ValueError, match="工作台"):
        original_passages(payload, store, "project")
    assert printed_text("0.2 is posi-\ntive") == printed_text("0.2 is positive")
    assert printed_text("−2") != printed_text("2")


def test_review_changes_only_polar_wording_and_keeps_model_claim(monkeypatch, tmp_path):
    seen = []

    def generate(_model, _encoder, row, _directory, _args, _device):
        seen.append(row["payload"])
        value = VisualAnswerReviewOutput.model_validate(
            {"verdicts": [{"claim_index": 0, "status": "supported", "reason": "原文支持。"}]}
        )
        return value, "", [], None, None

    monkeypatch.setattr(train_local_vlm, "generate", generate)
    row = {
        "payload": {"question": "Was the endpoint measured?", "sources": [{"source_id": "T1"}]},
        "images": {},
    }
    claims = [{"source_ids": ["T1"], "text": "Yes."}]
    args = SimpleNamespace(cited_review=False, polar_review_form="explicit")
    kept, _ = train_local_vlm.run_review(None, None, row, claims, tmp_path, args, None, None)
    assert kept == claims == [{"source_ids": ["T1"], "text": "Yes."}]
    assert (
        seen[0]["answer_claims"][0]["text"]
        == 'The proposed answer to the question "Was the endpoint measured?" is "Yes".'
    )
    assert seen[0]["sources"] == row["payload"]["sources"]


def test_score_requires_answer_and_matching_stored_pdf_page():
    query = "Which class?"
    rows = [
        {
            "id": "one",
            "snapshot_id": "snap",
            "paper_id": "paper",
            "payload": {
                "question": query,
                "sources": [
                    {"source_id": "P1", "page_number": 1, "pdf_sha256": "a"},
                    {"source_id": "P2", "page_number": 2, "pdf_sha256": "a"},
                ],
            },
        }
    ]
    gold = [
        {
            "id": "one",
            "snapshot_id": "snap",
            "paper_id": "paper",
            "question_id": "q",
            "after": [1, 2],
            "gold_figure_page": 2,
            "gold_paper_sha256": "a",
            "reference_answer": "neutral",
            "required_author_paragraphs": 0,
        }
    ]
    out = [
        {
            "id": "one",
            "snapshot_id": "snap",
            "paper_id": "paper",
            "question": query,
            "parsed_status": "answerable",
            "post_claims": [{"text": "neutral", "source_ids": ["P1"]}],
        }
    ]
    official = {
        "paper": {
            "qas": [
                {
                    "question_id": "q",
                    "question": query,
                    "answers": [{"answer": {"free_form_answer": "neutral"}}],
                }
            ]
        }
    }
    result = score(rows, gold, out, official)
    assert result["answer_match"] == result["gold_page_retrieved"] == 1
    assert result["gold_page_cited"] == result["answer_and_gold_page"] == 0
    rows[0]["payload"]["sources"][0]["pdf_sha256"] = "b"
    with pytest.raises(ValueError, match="原始文档"):
        score(rows, gold, out, official)


def test_full_passage_can_match_another_page_of_the_same_project_only():
    def chunk(key, doc, page, body):
        return {"id": key, "document_id": doc, "title": "fixture",
                "locator": f"第 {page} 页 · 字符 0–99", "text": body}

    original = chunk("our-short", "one", 1, "The instruments were calibrated.")
    same = chunk("our-answer", "one", 9, "The calibrated instruments record orange and blue spectra.")
    foreign = chunk("foreign", "other", 2, "Orange spectra and blue spectra.")
    store = SimpleNamespace(
        get=lambda project, kind, key: original if (project, kind, key) == ("p", "chunk", "our-short") else None,
        list=lambda project, kind: [original, same, foreign] if (project, kind) == ("p", "chunk") else [],
    )
    page = {"source_id": "P1", "kind": "page_image", "document_id": "one", "title": "fixture",
            "pdf_sha256": "a" * 64, "page_number": 1, "text": "", "text_evidence": [
                {"chunk_id": "our-short", "quote": "The instruments", "locator": original["locator"]},
            ]}
    payload = {"question": "instruments orange blue spectra", "sources": [page]}
    restored = full_retrieved_passages(payload, store, "p", across_paper=False)["sources"]
    across = full_retrieved_passages(payload, store, "p", across_paper=True)["sources"]
    assert restored[0]["text"] == original["text"] and not restored[1]["text_evidence"]
    assert (across[0]["chunk_id"], across[0]["page_number"], across[0]["text"]) == ("our-answer", 9, same["text"])
    assert across[1] == page


def test_polar_options_rotate_without_copying_claim_or_gold():
    import json

    class Capture:
        def apply_chat_template(self, messages, **kwargs):
            assert not kwargs["enable_thinking"]
            return messages[-1]["content"]

        def __call__(self, *, text, return_tensors):
            return json.loads(text[0])

    source = {"source_id": "T1", "kind": "chunk", "document_id": "paper", "chunk_id": "real",
              "title": "fixture", "text": "Stored source words for the comparison."}
    payload = {"question": "Is it true?", "sources": [source], "target": "answer_key_secret",
               "answer_claims": [{"text": "prior_claim_secret"}]}
    for rotation in range(3):
        encoded, choices = prompt_tokens(SimpleNamespace(processor=Capture()), payload, rotation)
        assert tuple(encoded["options"].values()) == choices == CHOICES[rotation:] + CHOICES[:rotation]
        assert "secret" not in json.dumps(encoded) and encoded["question"] == payload["question"]


def test_extractive_offsets_only_supervise_and_cite_real_source_characters():
    import re

    def tokens(text, **_):
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(spans))), "offset_mapping": spans}

    raw = "The answer is a light  blue dye. Results were consistent."
    source = {"source_id": "T1", "kind": "chunk", "document_id": "paper", "chunk_id": "source",
              "title": "fixture", "locator": "第 1 页", "text": raw}
    _, off = encode_source(tokens, "Does the blue dye work?", raw)
    first_ids, first = encode_source(tokens, "Does the blue dye work?", raw, "first")
    second_ids, second = encode_source(tokens, "Does the blue dye work?", raw, "second")
    assert first_ids == second_ids
    assert [v for v in first if v] == [v for v in second if v]
    assert max(i for i, v in enumerate(first) if v) < min(i for i, v in enumerate(second) if v)
    row = {"id": "test", "payload": {"sources": [source]}, "target": {"status": "answerable", "claims": [
        {"text": "light blue", "references": [{"source_id": "T1", "quote": raw.split(".")[0] + "."}]}
    ]}}
    n, [(a, b)] = supervision(row, [off])
    assert n == 0 and not off[0] and not off[-1]
    answer, binding = bound_answer([source], n, off[a][0], off[b][1])
    assert answer["claims"][0]["text"] == raw[binding["start"]:binding["end"]] == "light  blue"
    assert answer["claims"][0]["references"][0]["quote"] == raw[:binding["quote_end"]]
    assert supervision({**row, "target": {"status": "insufficient", "claims": []}}, [off]) == (1, [])
    with pytest.raises(ValueError, match="范围"):
        bound_answer([source], n, 2, len(raw) + 1)


def test_stored_document_identity_is_checked_independently_of_the_corpus_paper():
    actual = {"kind": "chunk", "source_id": "T1", "document_id": "real-document", "text": "source"}
    row = {"id": "q", "paper_id": "1900.12345", "document_id": "real-document",
           "payload": {"question": "Question?", "sources": [actual]}}
    validate_reader_input(row)

    def tokenizer(text, **_):
        start = text.index("source")
        return {"input_ids": [1], "offset_mapping": [(start, start + 6)]}

    ids, offsets = prepare(row, tokenizer)
    assert ids == ([1],) and offsets == ([(0, 6)],)
    with pytest.raises(ValueError, match="绑定"):
        prepare({**row, "document_id": "other-document"}, tokenizer)
    with pytest.raises(ValueError, match="只能"):
        validate_reader_input({**row, "target": "secret"})
    empty = {**row, "payload": {"question": "Question?", "sources": []}}
    validate_reader_input(empty)
    outcome = no_evidence(empty)
    assert outcome["served_output"] == {"status": "insufficient", "claims": []}
    assert outcome["binding"] is None and outcome["candidate"] is None
