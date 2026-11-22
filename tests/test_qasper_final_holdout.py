import json
import sys
from types import SimpleNamespace

import pytest

from research_agent.learning.qasper_final_holdout import (
    frozen_test_manifest,
    hybrid_ids,
    run,
    select_question,
    summarize,
    verify_frozen_manifest,
)
from research_agent.learning.qasper_hybrid_ce_study import sha256_file
from research_agent.retrieval import LexicalSnapshot


def chunks():
    return [
        {
            "id": "a",
            "document_id": "p",
            "paragraph_id": "p0",
            "title": "Alpha",
            "text": "alpha results",
            "locator": "p0",
            "start": 0,
            "end": 13,
        },
        {
            "id": "b",
            "document_id": "p",
            "paragraph_id": "p1",
            "title": "Beta",
            "text": "beta analysis",
            "locator": "p1",
            "start": 0,
            "end": 13,
        },
    ]


def test_freeze_ids_only_and_reject_overlap(tmp_path):
    dataset = tmp_path / "data"
    dataset.mkdir()
    source = dataset / "qasper-test-v0.3.json"
    source.write_text(json.dumps({f"p{i}": {} for i in range(25)}), encoding="utf-8")
    (dataset / "manifest.json").write_text(
        json.dumps({"splits": {"test": {"sha256": sha256_file(source)}}}), encoding="utf-8"
    )
    audit = tmp_path / "audit.json"
    audit.write_text(
        json.dumps({"excluded_papers": ["p0"], "candidate_papers": [f"p{i}" for i in range(1, 25)]}),
        encoding="utf-8",
    )
    result = frozen_test_manifest(dataset, audit, tmp_path / "frozen")
    assert len(result["paper_ids"]) == 24
    assert "p0" not in result["paper_ids"]
    assert (
        len(verify_frozen_manifest(dataset, tmp_path / "frozen" / "manifest.json", audit)["paper_ids"]) == 24
    )
    audit.write_text(
        json.dumps({"excluded_papers": ["p0"], "candidate_papers": [f"p{i}" for i in range(25)]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="不一致"):
        frozen_test_manifest(dataset, audit, tmp_path / "bad")
    with pytest.raises(ValueError, match="发生变化"):
        verify_frozen_manifest(dataset, tmp_path / "frozen" / "manifest.json", audit)


def test_hybrid_candidates_and_gold_free_selection(monkeypatch):
    corpus = chunks()
    ids = hybrid_ids("alpha", corpus, ["b", "a"], LexicalSnapshot(corpus))
    assert set(ids) == {"a", "b"}
    calls = []

    def fake_predict(model, pairs, batch_size):
        calls.extend(pairs)
        return [0.1, 0.9]

    monkeypatch.setattr("research_agent.learning.qasper_final_holdout.predict_raw", fake_predict)
    same_model = object()
    result = select_question("alpha", corpus, ids, same_model, same_model, len, 2)
    assert result["pretrained"]["selected_ids"] == result["selected"]["selected_ids"]
    assert len(calls) == 2
    assert all(len(pair) == 2 and pair[0] == "alpha" for pair in calls)
    assert all(set(value["selected_ids"]) <= set(ids) for value in result.values())
    with pytest.raises(ValueError, match="原论文"):
        select_question("alpha", corpus, ["not-from-paper"], same_model, same_model, len, 2)


def test_empty_test_denominator_is_explicit():
    result = summarize([])
    assert result["eligible"] == 0
    assert result["methods"]["rrf"]["complete_rate"] is None


@pytest.mark.parametrize("selected_for_use", ["pretrained", "fine_tuned"])
def test_full_holdout_flow_with_synthetic_data_and_models(tmp_path, monkeypatch, selected_for_use):
    dataset, embedding, model, reference = (
        tmp_path / name for name in ("dataset", "embedding", "model", "reference")
    )
    for folder in (dataset, embedding, model, reference):
        folder.mkdir()
    tuned_model = tmp_path / "tuned-model"
    tuned_model.mkdir()
    (embedding / "model.safetensors").write_bytes(b"safe-embedding-fixture")
    (embedding / "tokenizer.json").write_text("{}", encoding="utf-8")
    token_hash = sha256_file(embedding / "tokenizer.json")
    weight_hash = sha256_file(embedding / "model.safetensors")
    (reference / "protocol.json").write_text(
        json.dumps({"model_sha256": {"model.safetensors": weight_hash, "tokenizer.json": token_hash}}),
        encoding="utf-8",
    )
    text = "Alpha evidence confirms the result."
    paper = {
        "title": "Alpha paper",
        "full_text": [{"section_name": "Results", "paragraphs": [text]}],
        "qas": [
            {
                "question_id": "q1",
                "question": "alpha result",
                "answers": [
                    {
                        "answer": {
                            "unanswerable": False,
                            "evidence": [text],
                            "highlighted_evidence": ["Alpha evidence"],
                        }
                    }
                ],
            }
        ],
    }
    source = dataset / "qasper-test-v0.3.json"
    source.write_text(json.dumps({"p1": paper}), encoding="utf-8")
    (dataset / "manifest.json").write_text(
        json.dumps({"splits": {"test": {"sha256": sha256_file(source)}}}), encoding="utf-8"
    )
    audit = tmp_path / "audit.json"
    audit.write_text(json.dumps({"candidate_papers": ["p1"], "excluded_papers": []}), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "kind": "qasper_test_papers_fixed_before_training",
                "dataset_sha256": sha256_file(source),
                "prior_use_audit_sha256": sha256_file(audit),
                "paper_ids": ["p1"],
                "excluded_papers": [],
                "caveats": ["synthetic test"],
            }
        ),
        encoding="utf-8",
    )
    training = tmp_path / "training.json"
    selected_path = model if selected_for_use == "pretrained" else tuned_model
    training.write_text(
        json.dumps(
            {
                "selected_for_use": selected_for_use,
                "selected_model": str(selected_path),
                "best_trained_model": str(tuned_model),
            }
        ),
        encoding="utf-8",
    )

    class Scores:
        def cpu(self):
            return self

        def numpy(self):
            return self

        def __getitem__(self, position):
            return 0.5

    class Vector:
        @property
        def T(self):
            return self

        def __matmul__(self, other):
            return Scores()

    class Encoder:
        max_seq_length = 128

        def __init__(self, *args, **kwargs):
            pass

        def encode(self, *args, **kwargs):
            return Vector()

    class CE:
        instances = []

        def __init__(self, *args, **kwargs):
            self.instances.append(self)

    class Tokenizer:
        identity = {"sha256": token_hash}

        def __init__(self, *args, **kwargs):
            pass

        def count(self, value):
            return len(value.split())

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True, device_count=lambda: 1)),
    )
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=CE, SentenceTransformer=Encoder)
    )
    monkeypatch.setattr("research_agent.learning.qasper_final_holdout.LocalTokenizer", Tokenizer)
    monkeypatch.setattr("research_agent.learning.qasper_final_holdout.WEIGHT_SHA256", weight_hash)
    monkeypatch.setattr(
        "research_agent.learning.qasper_final_holdout.model_identity",
        lambda path: {"path": str(path.resolve())},
    )
    monkeypatch.setattr(
        "research_agent.learning.qasper_final_holdout.predict_raw",
        lambda model, pairs, batch: [0.5] * len(pairs),
    )
    args = SimpleNamespace(
        dataset_dir=dataset,
        manifest=manifest,
        audit=audit,
        training_report=training,
        baseline_model=model,
        embedding_model=embedding,
        tokenizer_json=embedding / "tokenizer.json",
        reference=reference,
        output=tmp_path / "result",
        batch_size=2,
        embedding_batch_size=2,
    )
    result = run(args)
    assert result["questions"] == 1
    assert result["paragraph"]["eligible"] == 1
    assert result["paragraph"]["methods"]["pretrained"]["complete_count"] == 1
    assert result["paragraph"]["methods"]["selected"]["complete_count"] == 1
    assert len(CE.instances) == (1 if selected_for_use == "pretrained" else 2)
