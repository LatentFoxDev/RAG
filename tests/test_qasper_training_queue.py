import json

import pytest

from research_agent.learning.qasper_diagnose import digest, run_diagnostic
from research_agent.learning.qasper_training_queue import export_queue, known_evidence_paragraphs


class Tokenizer:
    identity = {"test_only": True}
    count = staticmethod(len)

    def annotate(self, chunk):
        chunk.update(embedding_would_truncate=False, embedding_visible_end=chunk["end"])


@pytest.fixture
def data(tmp_path):
    source = tmp_path / "data"
    source.mkdir()
    qa = dict(
        question_id="train-q",
        question="alpha",
        answers=[
            dict(answer=dict(unanswerable=False, evidence=["alpha known"])),
            dict(answer=dict(unanswerable=False, evidence=["alpha mixed", "FLOAT SELECTED Table 1"])),
        ],
    )
    paper = dict(
        title="Paper",
        full_text=[
            dict(
                section_name="Results",
                paragraphs=["alpha known", "alpha mixed", "alpha unknown", "alpha  known"],
            )
        ],
        qas=[qa],
    )
    train = {"train-paper": paper}
    dev = {"dev-paper": {**paper, "qas": [{**qa, "question_id": "dev-q"}]}}
    manifest = {"splits": {}}
    for split, value in (("train", train), ("dev", dev)):
        raw = json.dumps(value).encode()
        (source / f"qasper-{split}-v0.3.json").write_bytes(raw)
        manifest["splits"][split] = {"sha256": digest(raw)}
    (source / "manifest.json").write_text(json.dumps(manifest))
    bundle = tmp_path / "train-bundle"
    run_diagnostic(source, bundle, Tokenizer(), split="train")
    return source, bundle


def test_mixed_annotation_text_and_duplicate_known_paragraphs_are_excluded(data, tmp_path):
    source, bundle = data
    out = tmp_path / "queue"
    result = export_queue(bundle, source, out)
    rows = [
        json.loads(line) for line in (out / "review-queue.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["candidate"]["text"] == "alpha unknown"
    assert rows[0]["relevance"] is None
    assert not rows[0]["training_use_allowed"]
    assert result["negative_labels_created"] == 0
    assert result["counts"]["known_evidence_candidates_excluded"] == 3
    with pytest.raises(FileExistsError):
        export_queue(bundle, source, out)


def test_dev_bundle_refused(data, tmp_path):
    source, _ = data
    bundle = tmp_path / "dev-bundle"
    run_diagnostic(source, bundle, Tokenizer(), split="dev")
    with pytest.raises(ValueError, match="只接受 train"):
        export_queue(bundle, source, tmp_path / "bad")


def test_overlap_refused_even_with_valid_checksums(data, tmp_path):
    source, bundle = data
    raw = (source / "qasper-train-v0.3.json").read_bytes()
    (source / "qasper-dev-v0.3.json").write_bytes(raw)
    manifest = json.loads((source / "manifest.json").read_text())
    manifest["splits"]["dev"]["sha256"] = digest(raw)
    (source / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="重叠"):
        export_queue(bundle, source, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_known_evidence_mapping_does_not_fuzzy_match():
    qa = dict(answers=[dict(answer=dict(evidence=["Alpha value"]))])
    assert known_evidence_paragraphs(qa, {"p": "alpha value", "q": "Alpha  value"}) == {"q"}
