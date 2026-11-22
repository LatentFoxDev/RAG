import json

import pytest

from research_agent.learning.data import load_examples, split_examples
from research_agent.learning.trec_verified_full import (
    build_records,
    document_split,
    text_identity,
    verified_labels,
)


def text_for_split(target, label):
    for index in range(1000):
        text = f"Scientific source {label} example {index} coronavirus evidence"
        if document_split(text_identity("title", text)) == target:
            return text
    raise AssertionError("could not find deterministic synthetic split")


def test_accepts_only_matching_explicit_judgments():
    beir = {("1", "a"): 2, ("1", "b"): 0, ("1", "c"): 1, ("1", "d"): -1}
    nist = {("1", "a"): 2, ("1", "b"): 1, ("1", "d"): -1}
    labels, counts = verified_labels(beir, nist)
    assert labels == {("1", "a"): 2}
    assert counts == {"verified": 1, "mismatched": 1, "absent_in_nist": 1, "unknown_or_unsupported_grade": 1}


def test_same_abstract_with_different_titles_has_same_document_split():
    assert text_identity("first title", "Same abstract.") == text_identity("other title", "Same abstract.")


def test_topic_and_document_splits_are_disjoint_and_data_loads(tmp_path):
    queries = {"1": "train question", "31": "validation question", "41": "test question"}
    documents = {}
    judgments = {}
    for qid, split in (("1", "train"), ("31", "val"), ("41", "test")):
        for grade in (0, 2):
            docid = f"{qid}-{grade}"
            documents[docid] = {"title": "title", "text": text_for_split(split, docid)}
            judgments[(qid, docid)] = grade
    # A document from the training source split cannot be selected for validation.
    judgments[("31", "1-2")] = 2
    records, counts = build_records(queries, documents, judgments)
    assert counts["judgment_masked_by_document_split"] == 1
    assert {r["split"] for r in records} == {"train", "val", "test"}
    assert len(records) == 6
    by_split = {
        split: {r["metadata"]["document_identity"] for r in records if r["split"] == split}
        for split in ("train", "val", "test")
    }
    assert not (by_split["train"] & by_split["val"])
    assert not (by_split["train"] & by_split["test"])
    assert not (by_split["val"] & by_split["test"])
    data = tmp_path / "examples.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    groups = split_examples(load_examples(data), seed=42)
    assert {split: len(groups[split]) for split in groups} == {"train": 2, "val": 2, "test": 2}


def test_ambiguous_duplicate_is_not_converted_into_a_negative():
    positive = text_for_split("train", "positive")
    ambiguous = text_for_split("train", "ambiguous")
    negative = text_for_split("train", "negative")
    docs = {
        "a": {"title": "title", "text": positive},
        "b": {"title": "title", "text": ambiguous},
        "c": {"title": "title", "text": ambiguous},
        "d": {"title": "title", "text": negative},
    }
    judgments = {("1", "a"): 2, ("1", "b"): 1, ("1", "c"): 0, ("1", "d"): 0}
    records, counts = build_records({"1": "scientific evidence"}, docs, judgments)
    assert counts["conflicting_duplicate_text_groups"] == 1
    assert {row["id"] for row in records} == {"a", "d"}


def test_unknown_grade_fails_instead_of_becoming_negative():
    with pytest.raises(ValueError, match="explicitly judged"):
        build_records({"1": "question"}, {"doc": {"title": "x", "text": "text"}}, {("1", "doc"): -1})
