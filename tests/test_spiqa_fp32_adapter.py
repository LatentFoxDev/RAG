"""Verify FP32 adapter restoration across the real Transformers/PEFT boundary."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from peft import LoraConfig  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from research_agent.learning import spiqa_fp32_adapter as loader  # noqa: E402


@pytest.fixture
def tiny_adapter(tmp_path, monkeypatch):
    config = Qwen2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    first = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16)
    first.add_adapter(LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    torch.manual_seed(42)
    for name, parameter in first.named_parameters():
        if "lora_" in name:
            parameter.data = torch.randn_like(parameter, dtype=torch.float32)
    first.save_pretrained(tmp_path, safe_serialization=True)
    second = Qwen2ForCausalLM(config).to(dtype=torch.bfloat16)
    second.load_adapter(str(tmp_path), is_trainable=False)
    for name, parameter in second.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.to(torch.bfloat16)

    class Facade:
        def __getitem__(self, index):
            class Holder:
                auto_model = second

            return Holder()

        def named_parameters(self):
            return second.named_parameters()

        def eval(self):
            second.eval()

    monkeypatch.setattr(loader, "load_model", lambda *args, **kwargs: Facade())
    return tmp_path


def test_fp32_adapter_restored_without_bf16_rounding(tiny_adapter):
    restored = loader.load_fp32_adapter(tiny_adapter, "cpu", quantized=False, adapter=tiny_adapter)
    assert all(
        parameter.dtype == torch.float32 for name, parameter in restored.named_parameters() if "lora_" in name
    )


def test_rejects_non_fp32_adapter(tiny_adapter):
    path = tiny_adapter / "adapter_model.safetensors"
    tensors = load_file(str(path), device="cpu")
    non_fp32 = tiny_adapter / "non-fp32"
    non_fp32.mkdir()
    save_file(
        {name: value.to(torch.bfloat16) for name, value in tensors.items()},
        str(non_fp32 / "adapter_model.safetensors"),
    )
    with pytest.raises(ValueError, match="不是 FP32"):
        loader.load_fp32_adapter(tiny_adapter, "cpu", quantized=False, adapter=non_fp32)
