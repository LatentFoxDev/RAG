"""Load FP32 LoRA weights without silently rounding them to a BF16 backbone."""

from __future__ import annotations

from pathlib import Path

from .spiqa_model import load_model


def load_fp32_adapter(model_dir: Path, device: str, *, quantized: bool, adapter: Path):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file

    if not adapter.is_dir() or not (adapter / "adapter_model.safetensors").is_file():
        raise ValueError("FP32 LoRA 适配器不存在")
    # Inject adapter structure first; some model wrappers initialize it using
    # the base dtype, so reload the source weights after explicitly upcasting.
    model = load_model(model_dir, device, quantized=quantized, adapter=adapter)
    parameters = [parameter for name, parameter in model.named_parameters() if "lora_" in name]
    if not parameters:
        raise ValueError("模型中没有 LoRA 参数")
    for parameter in parameters:
        parameter.data = parameter.data.to(torch.float32)
        parameter.requires_grad_(False)
    saved = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
    if not saved or any(tensor.dtype != torch.float32 for tensor in saved.values()):
        raise ValueError("指定适配器不是 FP32 LoRA")
    base = model[0].auto_model
    result = set_peft_model_state_dict(base, saved, adapter_name="default")
    if result.unexpected_keys:
        raise ValueError("FP32 LoRA 出现未识别的权重")
    restored = get_peft_model_state_dict(base, adapter_name="default")
    # Transformers saves adapter keys with a PEFT wrapper prefix, but exposes
    # the unwrapped state without that prefix. Reject collisions and omissions.
    expected = saved
    if set(expected) != set(restored):
        expected = {name.removeprefix("base_model.model."): value for name, value in saved.items()}
    if (
        len(expected) != len(saved)
        or set(expected) != set(restored)
        or any(
            restored[name].dtype != torch.float32
            or not torch.equal(expected[name], restored[name].detach().cpu())
            for name in expected
        )
    ):
        raise ValueError("FP32 LoRA 权重重新加载后未逐元素复现")
    model.eval()
    return model
