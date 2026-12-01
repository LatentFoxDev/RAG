"""Create a separate, streaming NF4 Qwen3-VL reranker checkpoint on CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from pathlib import Path

from research_agent.multimodal_reranker import _validate_checkpoint

SMALL_FILES = (
    "1_LogitScore/config.json",
    "1_CausalScoreHead/config.json",
    "README.md",
    "added_tokens.json",
    "additional_chat_templates/reranker.jinja",
    "chat_template.jinja",
    "config.json",
    "config_sentence_transformers.json",
    "generation_config.json",
    "merges.txt",
    "modules.json",
    "preprocessor_config.json",
    "sentence_bert_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "video_preprocessor_config.json",
    "vocab.json",
)


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_weights(source: Path) -> dict[str, str]:
    """Read only weight names from the existing checkpoint; reject path traversal."""
    index = source / "model.safetensors.index.json"
    if not index.exists():
        return {}
    mapping = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("源模型权重索引为空。")
    for key, name in mapping.items():
        if not isinstance(key, str) or not isinstance(name, str) or Path(name).name != name:
            raise ValueError("源模型权重索引包含无效路径。")
    return mapping


def verify_source(source: Path) -> tuple[int, dict[str, str]]:
    _, total = _validate_checkpoint(str(source))
    mapping = source_weights(source)
    names = sorted(set(mapping.values())) if mapping else ["model.safetensors"]
    hashes = {}
    marker = source / ".research-agent-verified.json"
    recorded = json.loads(marker.read_text(encoding="utf-8")).get("weights", {}) if marker.is_file() else {}
    for name in names:
        path = source / name
        value = digest_file(path)
        if name in recorded and value != recorded[name].get("sha256"):
            raise ValueError(f"源模型权重哈希不符：{name}")
        hashes[name] = value
        print(f"源权重校验完成：{name}", flush=True)
    return total, hashes


def linear_weight_names(source: Path, source_names: set[str]) -> set[str]:
    """Use the same module selection as Transformers' bitsandbytes quantizer."""
    import torch
    from accelerate import init_empty_weights
    from transformers import AutoConfig, AutoModelForImageTextToText, BitsAndBytesConfig
    from transformers.integrations.bitsandbytes import should_convert_module
    from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer

    config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    if getattr(config, "model_type", None) != "qwen3_vl" or getattr(config, "quantization_config", None):
        raise ValueError("源模型必须是未量化的 Qwen3-VL 检查点。")
    with init_empty_weights():
        model = AutoModelForImageTextToText.from_config(config, trust_remote_code=False)
    quantizer = Bnb4BitHfQuantizer(
        BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    )
    skip = quantizer.get_modules_to_not_convert(
        model, quantizer.quantization_config.llm_int8_skip_modules, model._keep_in_fp32_modules
    )
    expected = {
        name + ".weight"
        for name, module in model.named_modules()
        if type(module) is torch.nn.Linear and should_convert_module(name, skip)
    }
    missing = expected - source_names
    if missing:
        raise ValueError(f"源模型缺少 {len(missing)} 个应量化的线性层。")
    if not expected:
        raise ValueError("未找到可量化的线性层。")
    return expected


def quantize(source: Path, output: Path, device: str, shard_bytes: int) -> dict:
    import bitsandbytes as bnb
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import BitsAndBytesConfig

    source = source.resolve(strict=True)
    output = output.resolve()
    if output.exists() or output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("输出目录必须是不存在的新目录，不能覆盖源模型或其父目录。")
    if not device.startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("流式 NF4 量化需要 CUDA 设备。")
    if not 32 * 1024**2 <= shard_bytes <= 1024**3:
        raise ValueError("输出分片大小必须在 32 MiB 至 1 GiB 之间。")
    total_source, source_hashes = verify_source(source)
    if shutil.disk_usage(output.parent).free < int(total_source * 0.75) + 1_000_000_000:
        raise ValueError("磁盘可用空间不足，未创建输出目录。")
    source_map = source_weights(source)
    source_files = sorted(set(source_map.values())) if source_map else ["model.safetensors"]
    names_by_file = {}
    for filename in source_files:
        with safe_open(source / filename, framework="pt", device="cpu") as handle:
            names_by_file[filename] = list(handle.keys())
    all_names = {name for names in names_by_file.values() for name in names}
    if source_map and (
        all_names != set(source_map)
        or any(source_map[name] != filename for filename, names in names_by_file.items() for name in names)
    ):
        raise ValueError("源权重文件与索引不一致。")
    quant_names = linear_weight_names(source, all_names)
    print(f"准备量化 {len(quant_names)} 个线性层；其余张量保持原精度。", flush=True)
    output.mkdir(parents=False, exist_ok=False)
    for relative in SMALL_FILES:
        item = source / relative
        if item.is_file():
            if item.is_symlink():
                raise ValueError("源模型配置不能是符号链接。")
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, destination)

    config_path = output / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["quantization_config"] = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    ).to_dict()
    config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pending: dict[str, torch.Tensor] = {}
    pending_bytes = 0
    weight_map = {}
    output_hashes = {}
    shard_number = 0
    sample_errors = {}
    completed = 0

    def flush() -> None:
        nonlocal pending, pending_bytes, shard_number
        if not pending:
            return
        shard_number += 1
        name = f"model-{shard_number:05d}.safetensors"
        path = output / name
        if path.exists():
            raise ValueError("量化分片已存在，拒绝覆盖。")
        save_file(pending, path, metadata={"format": "pt"})
        for key in pending:
            weight_map[key] = name
        stat = path.stat()
        output_hashes[name] = {
            "size": stat.st_size,
            "sha256": digest_file(path),
            "mtime_ns": stat.st_mtime_ns,
        }
        pending = {}
        pending_bytes = 0

    for filename, names in names_by_file.items():
        with safe_open(source / filename, framework="pt", device="cpu") as handle:
            for name in names:
                tensor = handle.get_tensor(name)
                group = {}
                if name in quant_names:
                    original_gpu = tensor.to(device)
                    packed, state = bnb.functional.quantize_4bit(
                        original_gpu, quant_type="nf4", compress_statistics=True
                    )
                    category = (
                        "visual" if ".visual." in name else "text" if ".language_model." in name else None
                    )
                    if category and category not in sample_errors:
                        restored = bnb.functional.dequantize_4bit(packed, state).float()
                        reference = original_gpu.float()
                        denominator = max(float(reference.square().mean().sqrt()), 1e-12)
                        error = float((reference - restored).square().mean().sqrt()) / denominator
                        if not math.isfinite(error) or error > 0.3:
                            raise ValueError("量化抽样重建误差异常，已停止。")
                        sample_errors[category] = {"tensor": name, "relative_rmse": error}
                        del restored, reference
                    group[name] = packed.detach().cpu().contiguous()
                    for key, value in state.as_dict(packed=True).items():
                        group[f"{name}.{key}"] = value.detach().cpu().contiguous()
                    del packed, state, original_gpu
                    completed += 1
                    if completed % 25 == 0 or completed == len(quant_names):
                        print(f"已量化线性层：{completed}/{len(quant_names)}", flush=True)
                else:
                    group[name] = tensor.contiguous()
                group_bytes = sum(value.numel() * value.element_size() for value in group.values())
                if pending and pending_bytes + group_bytes > shard_bytes:
                    flush()
                pending.update(group)
                pending_bytes += group_bytes
                if pending_bytes >= shard_bytes:
                    flush()
                del tensor, group
        flush()
    if completed != len(quant_names):
        raise ValueError("源模型中有线性层未被量化。")
    index = {
        "metadata": {"total_size": sum(item["size"] for item in output_hashes.values())},
        "weight_map": weight_map,
    }
    (output / "model.safetensors.index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "source": str(source),
        "source_sha256": source_hashes,
        "quantization": "bitsandbytes-nf4-double",
        "quantized_linear_layers": completed,
        "source_bytes": total_source,
        "weights": output_hashes,
        "sample_relative_rmse": sample_errors,
        "limitations": "抽样重建检查不代表模型排序质量；运行前应进行真实图文推理和效果评估。",
    }
    (output / ".research-agent-quantized.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _validate_checkpoint(str(output))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--shard-mib", type=int, default=256)
    args = parser.parse_args()
    report = quantize(args.source, args.output, args.device, args.shard_mib * 1024**2)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "layers": report["quantized_linear_layers"],
                "bytes": sum(item["size"] for item in report["weights"].values()),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
