import hashlib
import json

import pytest

from research_agent.learning.qasper_diagnose import (
    budget_select,
    candidate_oracle,
    coverage,
    diagnose_question,
    paper_chunks,
    paragraph_cover,
    reference_sets,
    render_context,
    run_diagnostic,
)
from research_agent.retrieval import LexicalSnapshot, rank_chunks


def paper(*paragraphs):
    return dict(title="Paper", full_text=[dict(section_name="Results", paragraphs=list(paragraphs))])


def question(*sets):
    return dict(
        question_id="q1",
        question="alpha",
        answers=[dict(answer=dict(unanswerable=False, evidence=e)) for e in sets],
    )


def test_chunk_positions_reconstruct_nonwhitespace_source_and_split_paragraphs():
    chunks, paragraphs = paper_chunks("p", paper("  alpha beta\n gamma delta epsilon  ", "第二段 🧪"), 15, 4)
    for chunk in chunks:
        assert paragraphs[chunk["paragraph_id"]][chunk["start"] : chunk["end"]] == chunk["text"]
    refs, _, _ = reference_sets(question(list(paragraphs.values())), paragraphs)
    assert coverage(refs, chunks, paragraphs)["complete_any"]
    assert not coverage(refs, chunks[:1], paragraphs)["complete_any"]


def test_alternative_reference_sets_are_not_unioned():
    chunks, paragraphs = paper_chunks("p", paper("alpha", "beta", "gamma"), 900, 120)
    refs, _, _ = reference_sets(question(["alpha", "beta"], ["gamma"]), paragraphs)
    result = coverage(refs, [chunks[2]], paragraphs)
    assert result["complete_any"]
    assert [r["fraction"] for r in result["references"]] == [0, 1]


def test_missing_evidence_does_not_shrink_reference_into_success():
    chunks, paragraphs = paper_chunks("p", paper("alpha"), 900, 120)
    refs, audit, _ = reference_sets(question(["alpha", "missing"]), paragraphs)
    assert refs == []
    assert audit[0]["reason"] == "evidence_mapping_failed"
    assert not coverage(refs, chunks, paragraphs)["complete_any"]


def test_duplicate_occurrences_are_alternatives_not_extra_requirements():
    chunks, paragraphs = paper_chunks("p", paper("alpha beta", "alpha  beta"), 900, 120)
    refs, audit, _ = reference_sets(question(["alpha beta"]), paragraphs)
    assert audit[0]["ambiguous_matches"] == 1
    assert coverage(refs, [chunks[1]], paragraphs)["complete_any"]


def test_mapping_is_not_case_insensitive_or_fuzzy():
    _, paragraphs = paper_chunks("p", paper("Alpha beta"), 900, 120)
    assert not reference_sets(question(["alpha beta"]), paragraphs)[0]


@pytest.mark.parametrize("kind", ["figure", "unanswerable", "empty", "conflict"])
def test_unusable_or_conflicting_annotations_do_not_enter_primary_summary(kind):
    chunks, paragraphs = paper_chunks("p", paper("alpha"), 900, 120)
    qa = question(["alpha"])
    if kind == "figure":
        qa["answers"][0]["answer"]["evidence"].append("FLOAT SELECTED Table 1")
    elif kind == "empty":
        qa["answers"][0]["answer"]["evidence"] = []
    elif kind == "unanswerable":
        qa["answers"][0]["answer"]["unanswerable"] = True
    else:
        qa["answers"].append(dict(answer=dict(unanswerable=True, evidence=[])))
    row = diagnose_question(qa, chunks, paragraphs, LexicalSnapshot(chunks), 50, 8, 2048, len)
    assert not row["eligible_for_primary_summary"]


def test_budget_counts_headers_separators_and_keeps_fitting_lower_ranked_chunk():
    chunks, _ = paper_chunks("p", paper("alpha " * 20, "beta"), 900, 120)
    budget = len(render_context([chunks[1]]))
    selected, skipped, used = budget_select(chunks, budget, len)
    assert selected == [chunks[1]]
    assert skipped == [chunks[0]["id"]]
    assert used == budget
    assert budget_select([chunks[1]], budget - 1, len)[0] == []


def test_labels_never_change_candidates_or_selected_context():
    chunks, paragraphs = paper_chunks("p", paper("alpha alpha", "alpha beta", "gamma"), 900, 120)
    snapshot = LexicalSnapshot(chunks)
    rows = [
        diagnose_question(question([e]), chunks, paragraphs, snapshot, 2, 1, 2048, len)
        for e in ("alpha alpha", "alpha beta", "gamma")
    ]
    assert all(r["candidates"] == rows[0]["candidates"] for r in rows)
    assert all(r["selected_ids"] == rows[0]["selected_ids"] for r in rows)
    expected = rank_chunks("alpha", chunks, 2)
    assert rows[0]["candidates"] == [dict(chunk_id=c["id"], score=c["score"]) for c in expected]
    assert rows[-1]["first_loss_stage"] == "candidate_set_incomplete"
    loser = next(c for c in chunks if c["id"] == expected[1]["id"])
    row = diagnose_question(question([loser["text"]]), chunks, paragraphs, snapshot, 2, 1, 2048, len)
    assert row["first_loss_stage"] == "top_k_set_incomplete"
    winner = next(c for c in chunks if c["id"] == expected[0]["id"])
    row = diagnose_question(question([winner["text"]]), chunks, paragraphs, snapshot, 2, 1, 1, len)
    assert row["first_loss_stage"] == "budget_set_incomplete"


def test_embedding_visibility_does_not_remove_stored_evidence():
    chunks, paragraphs = paper_chunks("p", paper("alpha beta"), 900, 120)
    refs, _, _ = reference_sets(question(["alpha beta"]), paragraphs)
    chunks[0]["embedding_visible_end"] = 5
    assert coverage(refs, chunks, paragraphs)["complete_any"]
    assert not coverage(refs, chunks, paragraphs, visible_only=True)["complete_any"]


def test_oracle_distinguishes_rank_failure_from_k_capacity():
    chunks, paragraphs = paper_chunks("p", paper("abcdefghijklmno", "alternative"), 6, 2)
    refs, _, _ = reference_sets(question(["abcdefghijklmno"]), paragraphs)
    result = candidate_oracle(refs, chunks, paragraphs, 2, 2048, len)
    assert result["minimum_chunks_for_complete_reference"] == 4
    assert not result["possible_with_top_k"]
    refs, _, _ = reference_sets(question(["abcdefghijklmno"], ["alternative"]), paragraphs)
    assert candidate_oracle(refs, chunks, paragraphs, 3, 2048, len)["possible_with_top_k"]


def test_interval_oracle_ignores_whitespace_but_not_missing_characters():
    chunks = [dict(id="a", start=0, end=3), dict(id="b", start=5, end=8)]
    assert paragraph_cover(chunks, "abc  def") == chunks
    assert paragraph_cover(chunks, "abcXXdef") is None


class CharacterTokenizer:
    identity = {"test_only": True}
    count = staticmethod(len)

    def annotate(self, chunk):
        chunk.update(embedding_would_truncate=False, embedding_visible_end=chunk["end"])


def dataset(tmp_path):
    source = tmp_path / "dataset"
    source.mkdir()
    data = {"p": {**paper("alpha", "beta"), "qas": [question(["alpha"])]}}
    raw = json.dumps(data).encode()
    (source / "qasper-dev-v0.3.json").write_bytes(raw)
    (source / "manifest.json").write_text(
        json.dumps({"splits": {"dev": {"sha256": hashlib.sha256(raw).hexdigest()}}})
    )
    return source


def test_offline_run_has_provenance_and_refuses_overwrites(tmp_path):
    source = dataset(tmp_path)
    output = tmp_path / "results"
    report = run_diagnostic(source, output, CharacterTokenizer())
    assert report["questions"] == report["primary_questions"] == 1
    assert report["complete_set_counts"]["context"] == 1
    assert not report["embedding_visibility_probe"]["actual_embedding_inference"]
    assert set(report["artifact_sha256"]) == {"corpus.jsonl", "queries.jsonl"}
    before = (output / "queries.jsonl").read_bytes()
    with pytest.raises(FileExistsError):
        run_diagnostic(source, output, CharacterTokenizer())
    assert (output / "queries.jsonl").read_bytes() == before


def test_modified_dataset_and_test_split_are_rejected(tmp_path):
    source = dataset(tmp_path)
    with pytest.raises(ValueError, match="不读取测试集"):
        run_diagnostic(source, tmp_path / "test-run", CharacterTokenizer(), split="test")
    (source / "qasper-dev-v0.3.json").write_text("{}")
    with pytest.raises(ValueError, match="SHA-256"):
        run_diagnostic(source, tmp_path / "bad-run", CharacterTokenizer())
    assert not (tmp_path / "bad-run").exists()
