import copy
import json
import sys
from types import SimpleNamespace

import pytest

from research_agent.neural_ranker import NeuralRankerError, clear_model_cache, rerank_local


@pytest.fixture(autouse=True)
def isolated_model_cache():
    clear_model_cache()
    yield
    clear_model_cache()


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "checkpoint"
    path.mkdir()
    (path / "config.json").write_text(json.dumps({"max_position_embeddings": 512}), encoding="utf-8")
    (path / "tokenizer_config.json").write_text(json.dumps({"model_max_length": 256}), encoding="utf-8")
    # The fake adapter never parses weights; this is an explicit offline fixture.
    (path / "model.safetensors").write_bytes(b"mock-weights-not-a-real-model")
    return path


def chunks():
    return [
        {"id": "a", "document_id": "source-a", "title": "甲", "text": "候选原文一。", "locator": "段 1"},
        {"id": "b", "document_id": "source-b", "title": "乙", "text": "候选原文二。", "locator": "段 2"},
    ]


def fake_encoder(monkeypatch, scores=None, fail=None):
    calls = {"loads": [], "predicts": []}

    class FakeCrossEncoder:
        def __init__(self, path, **kwargs):
            calls["loads"].append((path, kwargs))
            if fail == "load":
                raise RuntimeError("internal load details")

        def predict(self, pairs, **kwargs):
            calls["predicts"].append((pairs, kwargs))
            if fail == "predict":
                raise RuntimeError("internal inference details")
            return [0.2, 0.9] if scores is None else scores

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    return calls


def test_local_predict_reorders_preserves_sources_and_loads_only_once(monkeypatch, checkpoint):
    calls = fake_encoder(monkeypatch)
    source = chunks()
    before = copy.deepcopy(source)
    first = rerank_local("新问题", source, str(checkpoint), limit=1)
    second = rerank_local("不同问题", source, str(checkpoint), limit=2)
    assert [row["id"] for row in first] == ["b"]
    assert [row["id"] for row in second] == ["b", "a"]
    assert first[0]["text"] == before[1]["text"]
    assert first[0]["document_id"] == "source-b"
    assert first[0]["locator"] == "段 2"
    assert source == before
    assert len(calls["loads"]) == 1
    assert len(calls["predicts"]) == 2
    settings = calls["loads"][0][1]
    assert settings["local_files_only"] is True
    assert settings["trust_remote_code"] is False
    assert settings["model_kwargs"] == {"use_safetensors": True}
    assert settings["device"] == "cpu"
    assert settings["max_length"] == 256
    assert calls["predicts"][0][0][1] == ("新问题", "乙\n候选原文二。")


def test_device_and_checkpoint_changes_invalidate_cache(monkeypatch, checkpoint):
    calls = fake_encoder(monkeypatch)
    rerank_local("q", chunks(), str(checkpoint))
    rerank_local("q", chunks(), str(checkpoint), device="cuda:0")
    assert len(calls["loads"]) == 2
    assert calls["loads"][1][1]["device"] == "cuda:0"
    (checkpoint / "model.safetensors").write_bytes(b"updated mock weights with different size")
    rerank_local("q", chunks(), str(checkpoint), device="cuda:0")
    assert len(calls["loads"]) == 3


@pytest.mark.parametrize(
    "scores",
    [
        [float("nan"), 1.0],
        [0.0, float("inf")],
        [True, 0.0],
        ["0.1", "0.9"],
        [[0.1], [0.9]],
        [0.1],
        [],
        0.5,
        [10**400, 0.2],
    ],
)
def test_nonfinite_and_wrong_shape_outputs_rejected(monkeypatch, checkpoint, scores):
    fake_encoder(monkeypatch, scores=scores)
    with pytest.raises(NeuralRankerError):
        rerank_local("q", chunks(), str(checkpoint))


@pytest.mark.parametrize("stage", ["load", "predict"])
def test_model_errors_are_readable_and_do_not_return_false_results(monkeypatch, checkpoint, stage):
    fake_encoder(monkeypatch, fail=stage)
    with pytest.raises(NeuralRankerError, match="失败") as error:
        rerank_local("q", chunks(), str(checkpoint))
    assert "internal" not in str(error.value)


def test_empty_candidates_do_not_load_model(monkeypatch, checkpoint):
    calls = fake_encoder(monkeypatch)
    assert rerank_local("q", [], str(checkpoint)) == []
    assert rerank_local(" ", chunks(), str(checkpoint)) == []
    assert calls["loads"] == []


def test_missing_weights_and_remote_id_never_invoke_loader(monkeypatch, checkpoint):
    calls = fake_encoder(monkeypatch)
    with pytest.raises(NeuralRankerError):
        rerank_local("q", chunks(), "https://models.example/remote")
    (checkpoint / "model.safetensors").unlink()
    (checkpoint / "pytorch_model.bin").write_bytes(b"pickle is deliberately not supported")
    with pytest.raises(NeuralRankerError, match="safetensors"):
        rerank_local("q", chunks(), str(checkpoint))
    assert calls["loads"] == []


def test_input_bounds_checked_before_loading(monkeypatch, checkpoint):
    calls = fake_encoder(monkeypatch)
    with pytest.raises(ValueError, match="4000"):
        rerank_local("q" * 4001, chunks(), str(checkpoint))
    with pytest.raises(ValueError, match="100"):
        rerank_local("q", chunks() * 51, str(checkpoint))
    with pytest.raises(ValueError, match="过长"):
        rerank_local("q", [chunks()[0] | {"text": "x" * 20001}], str(checkpoint))
    with pytest.raises(ValueError, match="device"):
        rerank_local("q", chunks(), str(checkpoint), device="remote")
    assert calls["loads"] == []


def test_numpy_style_scores_and_ties_are_stable(monkeypatch, checkpoint):
    class ArrayLike:
        def tolist(self):
            return [0.5, 0.5]

    fake_encoder(monkeypatch, scores=ArrayLike())
    result = rerank_local("q", chunks()[::-1], str(checkpoint))
    assert [row["id"] for row in result] == ["a", "b"]
