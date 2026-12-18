import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from research_agent.multimodal_reranker import (
    MultimodalRerankerError,
    QwenVLReranker,
    _validate_checkpoint,
    rerank_candidates,
)


def write_checkpoint(path, shards):
    (path / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}), encoding="utf-8")
    (path / "config_sentence_transformers.json").write_text(
        json.dumps({"model_type": "CrossEncoder"}), encoding="utf-8"
    )
    (path / "sentence_bert_config.json").write_text(
        json.dumps({"transformer_task": "any-to-any", "modality_config": {"text": {}, "image": {}}}),
        encoding="utf-8",
    )
    (path / "score").mkdir(exist_ok=True)
    (path / "score" / "config.json").write_text("{}", encoding="utf-8")
    (path / "modules.json").write_text(
        json.dumps(
            [
                {"type": "sentence_transformers.base.modules.transformer.Transformer"},
                {
                    "type": "sentence_transformers.cross_encoder.modules.logit_score.LogitScore",
                    "path": "score",
                },
            ]
        ),
        encoding="utf-8",
    )
    (path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"tensor-{i}": name for i, name in enumerate(shards)}}), encoding="utf-8"
    )


@pytest.mark.parametrize(
    ("device", "supports_bf16", "expected"),
    [
        ("cpu", False, "fp32"),
        ("cuda:0", True, "bf16"),
        ("cuda:0", False, "fp16"),
    ],
)
def test_model_uses_the_numeric_type_supported_by_device(
    tmp_path, monkeypatch, device, supports_bf16, expected
):
    write_checkpoint(tmp_path, ["one.safetensors"])
    (tmp_path / "one.safetensors").write_bytes(b"one")
    events = []

    def mem_get_info(_):
        free = 2_000_000_000 if "release" in events else 400_000_000
        events.append("check")
        return free, 2_000_000_000

    fake_torch = SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        device=lambda item: item,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=mem_get_info,
            device=lambda _: nullcontext(),
            is_bf16_supported=lambda: supports_bf16,
            empty_cache=lambda: events.append("release"),
        ),
    )
    captured = {}

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def supports(self, modality):
            return modality == "image"

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    reranker = QwenVLReranker(str(tmp_path), device)
    model = reranker._load()
    assert reranker._load() is model
    assert captured["model_kwargs"]["torch_dtype"] == expected
    assert events == (["release", "check"] if device == "cuda:0" else [])


def test_nf4_passes_explicit_cuda_quantization_and_limits_image_size(tmp_path, monkeypatch):
    write_checkpoint(tmp_path, ["one.safetensors"])
    (tmp_path / "one.safetensors").write_bytes(b"one")
    fake_torch = SimpleNamespace(
        float32="fp32",
        float16="fp16",
        bfloat16="bf16",
        device=lambda _: SimpleNamespace(index=0),
        cuda=SimpleNamespace(
            is_available=lambda: True,
            mem_get_info=lambda _: (3_000_000_000, 4_000_000_000),
            device=lambda _: nullcontext(),
            is_bf16_supported=lambda: False,
            empty_cache=lambda: None,
        ),
    )
    captured = {}

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs):
            captured.update(kwargs)

        def supports(self, modality):
            return modality == "image"

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(BitsAndBytesConfig=lambda **kw: kw))
    reranker = QwenVLReranker(str(tmp_path), "cuda:0", quantization="nf4")
    reranker._load()
    assert captured["model_kwargs"]["quantization_config"]["bnb_4bit_quant_type"] == "nf4"
    assert captured["model_kwargs"]["quantization_config"]["bnb_4bit_compute_dtype"] == "fp16"
    assert captured["model_kwargs"]["device_map"] == {"": 0}
    assert captured["processor_kwargs"]["max_pixels"] == 360_000
    assert "NF4" in reranker.identity


def test_nf4_rejects_cpu_without_silent_fallback(tmp_path, monkeypatch):
    write_checkpoint(tmp_path, ["one.safetensors"])
    (tmp_path / "one.safetensors").write_bytes(b"one")
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="fp32"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=object))
    with pytest.raises(MultimodalRerankerError, match="需要 CUDA"):
        QwenVLReranker(str(tmp_path), "cpu", quantization="nf4")._load()
    with pytest.raises(ValueError, match="量化方式"):
        QwenVLReranker(str(tmp_path), "cuda", quantization="unknown")


def test_optional_lora_adapter_is_local_validated_and_loaded_for_inference(tmp_path, monkeypatch):
    model_path, adapter = tmp_path / "model", tmp_path / "adapter"
    model_path.mkdir()
    adapter.mkdir()
    write_checkpoint(model_path, ["one.safetensors"])
    (model_path / "one.safetensors").write_bytes(b"one")
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA"}), encoding="utf-8")
    (adapter / "adapter_model.safetensors").write_bytes(b"one")
    captured = {}

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs):
            pass

        def supports(self, modality):
            return modality == "image"

        def load_adapter(self, path, *, is_trainable):
            captured["adapter"] = (path, is_trainable)

        def eval(self):
            captured["eval"] = True

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(float32="fp32"))
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    reranker = QwenVLReranker(str(model_path), "cpu", adapter_dir=str(adapter))
    reranker._load()
    assert captured == {"adapter": (str(adapter.resolve()), False), "eval": True}
    assert "LoRA" in reranker.identity
    (adapter / "adapter_config.json").write_text(json.dumps({"peft_type": "OTHER"}), encoding="utf-8")
    with pytest.raises(MultimodalRerankerError, match="适配器"):
        QwenVLReranker(str(model_path), "cpu", adapter_dir=str(adapter))


def test_checkpoint_rejects_incomplete_and_outside_shards(tmp_path):
    write_checkpoint(tmp_path, ["one.safetensors", "two.safetensors"])
    (tmp_path / "one.safetensors").write_bytes(b"one")
    with pytest.raises(MultimodalRerankerError):
        _validate_checkpoint(str(tmp_path))
    (tmp_path / "two.safetensors").write_bytes(b"two")
    assert _validate_checkpoint(str(tmp_path))[1] == 6
    write_checkpoint(tmp_path, ["../foreign.safetensors"])
    with pytest.raises(MultimodalRerankerError):
        _validate_checkpoint(str(tmp_path))


def test_managed_download_is_not_loadable_until_verified(tmp_path):
    write_checkpoint(tmp_path, ["one.safetensors"])
    (tmp_path / "one.safetensors").write_bytes(b"one")
    (tmp_path / ".research-agent-download.json").write_text("{}", encoding="utf-8")
    with pytest.raises(MultimodalRerankerError):
        _validate_checkpoint(str(tmp_path))
    (tmp_path / ".research-agent-verified.json").write_text(
        json.dumps(
            {
                "weights": {
                    "one.safetensors": {
                        "size": 3,
                        "mtime_ns": (tmp_path / "one.safetensors").stat().st_mtime_ns,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    assert _validate_checkpoint(str(tmp_path))[1] == 3
    (tmp_path / "one.safetensors").write_bytes(b"one-more-byte")
    with pytest.raises(MultimodalRerankerError):
        _validate_checkpoint(str(tmp_path))


def test_managed_quantized_checkpoint_rejects_changed_shards(tmp_path):
    write_checkpoint(tmp_path, ["one.safetensors"])
    shard = tmp_path / "one.safetensors"
    shard.write_bytes(b"one")
    marker = tmp_path / ".research-agent-quantized.json"
    marker.write_text(
        json.dumps(
            {
                "quantization": "bitsandbytes-nf4-double",
                "weights": {"one.safetensors": {"size": 3, "mtime_ns": shard.stat().st_mtime_ns}},
            }
        ),
        encoding="utf-8",
    )
    assert _validate_checkpoint(str(tmp_path))[1] == 3
    with pytest.raises(ValueError, match="已经量化"):
        QwenVLReranker(str(tmp_path), "cuda", quantization="nf4")
    shard.write_bytes(b"changed")
    with pytest.raises(MultimodalRerankerError):
        _validate_checkpoint(str(tmp_path))


def test_reranking_text_only_candidates_preserves_source_and_is_atomic():
    class Reranker:
        identity = "test"

        def predict(self, query, documents):
            assert query == {"text": "question"}
            assert all("image" not in document for document in documents)
            return [0.1, 0.9]

    candidates = [
        {"id": "chunk:1", "kind": "chunk", "title": "first", "text": "one", "score": 0.5},
        {"id": "chunk:2", "kind": "chunk", "title": "second", "text": "two", "score": 0.2},
    ]
    ranked, trace = rerank_candidates(None, "pid", "question", None, candidates, [], Reranker(), limit=1)
    assert ranked[0]["id"] == "chunk:2"
    assert ranked[0]["retrieval_score"] == 0.2
    assert ranked[0]["retrieval_rank"] == 2
    assert ranked[0]["rerank_score"] == 0.9
    assert "rerank_score" not in candidates[1]
    assert trace["page_candidates"] == 0


def test_reranking_bounds_render_batches_and_orders_scores_across_batches():
    class Reranker:
        identity = "test"

        def __init__(self):
            self.batch_sizes = []

        def predict(self, query, documents):
            self.batch_sizes.append(len(documents))
            return [float(document["text"].split("\n")[-1]) for document in documents]

    candidates = [
        {"id": f"chunk:{i}", "kind": "chunk", "title": "doc", "text": str(i), "score": 0.1} for i in range(7)
    ]
    reranker = Reranker()
    ranked, trace = rerank_candidates(None, "pid", "question", None, candidates, [], reranker, limit=3)
    assert reranker.batch_sizes == [4, 3]
    assert [item["id"] for item in ranked] == ["chunk:6", "chunk:5", "chunk:4"]
    assert trace["candidates"] == 7


def test_reranking_does_not_publish_partial_scores_if_later_batch_fails():
    class Reranker:
        identity = "test"

        def __init__(self):
            self.calls = 0

        def predict(self, query, documents):
            self.calls += 1
            return [1.0] * len(documents) if self.calls == 1 else [float("nan")]

    candidates = [
        {"id": f"chunk:{i}", "kind": "chunk", "title": "doc", "text": str(i), "score": 0.1} for i in range(5)
    ]
    with pytest.raises(MultimodalRerankerError):
        rerank_candidates(None, "pid", "question", None, candidates, [], Reranker(), limit=3)
    assert all("rerank_score" not in candidate for candidate in candidates)


def test_reranking_rejects_a_page_not_in_the_current_project():
    class Reranker:
        identity = "test"

        def predict(self, query, documents):
            raise AssertionError("foreign page must not reach the model")

    candidate = {"id": "other:p1", "kind": "page", "document_id": "other", "page_number": 1, "score": 1}
    with pytest.raises(MultimodalRerankerError, match="当前课题"):
        rerank_candidates(None, "project", "question", None, [candidate], [], Reranker(), limit=1)
