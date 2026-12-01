import json

import pytest

from research_agent.learning.qasper_hard_negative_audit import assess, neighbor, prepare, sha


def fixture_data():
    def chunk(n, text):
        return {
            "id": f"p:s0:p{n}:c0",
            "document_id": "p",
            "paragraph_id": f"p:s0:p{n}",
            "title": "",
            "text": text,
            "locator": str(n),
        }

    chunks = [
        chunk(0, "keyword original evidence"),
        chunk(1, "keyword neighbor"),
        chunk(3, "keyword other question evidence"),
        chunk(5, "keyword original weak"),
        chunk(7, "keyword hard candidate"),
        chunk(9, "unrelated"),
    ]
    q = {
        "query_id": "q",
        "paper_id": "p",
        "query": "keyword",
        "split": "train",
        "paragraph_reference_alternatives": [{"paragraph_alternatives": [["p:s0:p0"]]}],
        "positive_candidates": [{"chunk": chunks[0]}],
        "original_random_weak_negative": {
            "id": chunks[3]["id"],
            "title": "",
            "text": chunks[3]["text"],
            "metadata": {"paragraph_id": chunks[3]["paragraph_id"]},
        },
    }
    return q, chunks


def test_deterministic_exclusion_and_risk_audit():
    q, chunks = fixture_data()
    ranked, eligible, audit = assess(q, chunks, {"p:s0:p3"})
    assert eligible[0][1]["paragraph_id"] == "p:s0:p7"
    assert {c["paragraph_id"] for _, c in ranked} >= {"p:s0:p0", "p:s0:p1", "p:s0:p3"}
    assert audit["top20_own_reference"] == 1
    assert audit["top20_adjacent_reference"] == 1
    assert audit["top20_other_question_reference"] == 1
    assert neighbor("p:s0:p1", {"p:s0:p0"})
    assert not neighbor("p:s1:p1", {"p:s0:p0"})
    assert assess(q, chunks, {"p:s0:p3"}) == (ranked, eligible, audit)


def test_preparation_requires_frozen_train_inputs(tmp_path):
    q, chunks = fixture_data()

    def dump(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    plan, corpus = tmp_path / "plan", tmp_path / "corpus"
    plan.write_text(json.dumps(q) + "\n", encoding="utf-8")
    corpus.write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    summary, manifest = tmp_path / "summary", tmp_path / "manifest"
    dump(summary, {"split": "train", "artifact_sha256": {"corpus.jsonl": sha(corpus)}})
    dump(manifest, {"plan_sha256": sha(plan)})
    out = tmp_path / "result"
    prepare(plan, corpus, summary, manifest, out)
    sample = json.loads((out / "hard-negative-pairs.jsonl").read_text(encoding="utf-8"))
    assert sample["hard_negative"]["id"] != sample["weak_negative"]["id"]
    assert sample["hard_negative"]["paragraph_id"] not in {"p:s0:p0", "p:s0:p1"}
    with pytest.raises(FileExistsError):
        prepare(plan, corpus, summary, manifest, out)
    dump(summary, {"split": "test", "artifact_sha256": {"corpus.jsonl": sha(corpus)}})
    with pytest.raises(ValueError, match="train"):
        prepare(plan, corpus, summary, manifest, tmp_path / "other")
