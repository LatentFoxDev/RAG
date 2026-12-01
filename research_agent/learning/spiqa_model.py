"""Qwen3-VL reranker loading for frozen SPIQA comparisons and QLoRA experiments."""

from __future__ import annotations

from pathlib import Path

from research_agent.multimodal_reranker import PROMPT, _validate_checkpoint

MAX_PIXELS = 600 * 600
MIN_PIXELS = 28 * 28
MAX_LENGTH = 4096


def load_model(
    model_dir: Path, device: str, *, quantized: bool, trainable: bool = False, adapter: Path | None = None
):
    import torch
    from sentence_transformers import CrossEncoder

    _validate_checkpoint(str(model_dir))
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("SPIQA 实验需要明确的 CUDA 设备")
    if trainable and (not quantized or adapter is not None):
        raise ValueError("实验训练要求新建 4-bit LoRA，而不是覆盖已有模型")
    kwargs = {"torch_dtype": torch.bfloat16, "use_safetensors": True}
    if quantized:
        from transformers import BitsAndBytesConfig

        local_device = torch.device(device).index
        if local_device is None:
            local_device = torch.cuda.current_device()
        kwargs.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
            device_map={"": local_device},
        )
    model = CrossEncoder(
        str(model_dir),
        device=device,
        local_files_only=True,
        trust_remote_code=False,
        max_length=MAX_LENGTH,
        model_kwargs=kwargs,
        processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
    )
    if not model.supports("image"):
        raise ValueError("重排器没有图片输入能力")
    if quantized:
        from peft import prepare_model_for_kbit_training

        backbone = model[0].auto_model
        backbone.config.use_cache = False
        model[0].auto_model = prepare_model_for_kbit_training(
            backbone,
            use_gradient_checkpointing=trainable,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    if trainable:
        from peft import LoraConfig

        model.add_adapter(
            LoraConfig(
                r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none"
            )
        )
        trainable_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
        if not trainable_names or any("lora_" not in name for name in trainable_names):
            raise ValueError("量化模型的可训练参数不是预期的 LoRA 参数")
        model.train()
    else:
        if adapter is not None:
            if not adapter.is_dir() or not (adapter / "adapter_model.safetensors").is_file():
                raise ValueError("本地 LoRA 权重不存在")
            # The explicit local directory prevents Hub resolution; Transformers 5 rejects local_files_only here.
            model.load_adapter(str(adapter), is_trainable=False)
        model.eval()
    return model


def preprocess_pair(model, query: str, document: dict, device: str):
    from sentence_transformers.util import batch_to_device

    inputs = model.preprocess([({"text": query}, document)], prompt=PROMPT)
    return batch_to_device(inputs, device)


def load_document(root: Path, candidate: dict, modality: str) -> dict:
    if modality not in {"both", "image", "caption"}:
        raise ValueError("未知的 SPIQA 输入模态")
    document = {}
    if modality in {"both", "caption"}:
        document["text"] = candidate["caption"][:4000].strip() or "[no caption]"
    if modality in {"both", "image"}:
        from PIL import Image

        path = (root / candidate["image"]).resolve(strict=True)
        if not path.is_relative_to(root.resolve() / "images"):
            raise ValueError("SPIQA 图片位于实验目录之外")
        with Image.open(path) as image:
            image.load()
            document["image"] = image.convert("RGB")
    return document
