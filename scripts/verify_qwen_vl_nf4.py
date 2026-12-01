"""Verify a generated NF4 checkpoint; optionally refresh timestamps after a copy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_agent.multimodal_reranker import _validate_checkpoint
from scripts.quantize_qwen_vl_nf4 import digest_file


def verify(directory: Path, *, refresh_timestamps: bool = False) -> int:
    directory = directory.resolve(strict=True)
    marker = directory / ".research-agent-quantized.json"
    record = json.loads(marker.read_text(encoding="utf-8"))
    index = json.loads((directory / "model.safetensors.index.json").read_text(encoding="utf-8"))
    weights = record.get("weights")
    mapping = index.get("weight_map")
    if (
        record.get("quantization") != "bitsandbytes-nf4-double"
        or not isinstance(weights, dict)
        or not isinstance(mapping, dict)
        or not weights
        or set(weights) != set(mapping.values())
    ):
        raise ValueError("量化记录与模型分片索引不一致。")
    timestamps = {}
    for name, metadata in weights.items():
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("量化分片路径无效。")
        path = directory / name
        if path.is_symlink() or not path.is_file() or path.stat().st_size != metadata["size"]:
            raise ValueError(f"量化分片缺失或大小不符：{name}")
        if digest_file(path) != metadata["sha256"]:
            raise ValueError(f"量化分片哈希不符：{name}")
        timestamps[name] = path.stat().st_mtime_ns
        print(f"分片校验通过：{name}", flush=True)
    stale = [name for name in weights if weights[name].get("mtime_ns") != timestamps[name]]
    if stale and not refresh_timestamps:
        raise ValueError("分片内容正确但时间戳发生变化；可使用 --refresh-timestamps 更新记录。")
    if stale:
        for name, timestamp in timestamps.items():
            weights[name]["mtime_ns"] = timestamp
        marker.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _validate_checkpoint(str(directory))
    return len(weights)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--refresh-timestamps", action="store_true")
    args = parser.parse_args()
    count = verify(args.model_dir, refresh_timestamps=args.refresh_timestamps)
    print(f"量化权重校验完成：{count} 个分片。", flush=True)


if __name__ == "__main__":
    main()
