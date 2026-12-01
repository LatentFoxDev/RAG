"""Verify the pinned 8B checkpoint without network access."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from research_agent.multimodal_reranker import _validate_checkpoint

REPO = "Qwen/Qwen3-VL-Reranker-8B"
REVISION = "b212dc8c91a8164aef1ea2de9c1a867611e75c04"
WEIGHTS = {
    "model-00001-of-00004.safetensors": (
        4998056552,
        "00db2779f4c81c18a551b05ee617a4012af2601ec47181c15629ae756ef367d6",
    ),
    "model-00002-of-00004.safetensors": (
        4915962464,
        "6ef4ccabf1f72c42eed016adca6d46528e66875171268e5ff603c1df2f97fa3d",
    ),
    "model-00003-of-00004.safetensors": (
        4915962496,
        "f036e887d2b27b56a3b22fe200bbdd7e0c8f075100f87bd2b6653fa8fca02973",
    ),
    "model-00004-of-00004.safetensors": (
        2704357976,
        "723d600bc3947051da769a35fb7bb62419d60d558bee7e9c9bb15919ccc79190",
    ),
}


def main():
    parser = argparse.ArgumentParser(description="离线校验固定版本的 Qwen3-VL 8B 重排模型")
    parser.add_argument("--model-dir", required=True, type=Path)
    directory = parser.parse_args().model_dir.resolve(strict=True)
    marker = directory / ".research-agent-download.json"
    identity = {"repo": REPO, "revision": REVISION}
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != identity:
        raise SystemExit("目录属于其他模型版本，拒绝写入校验记录。")
    verified = {**identity, "weights": {}}
    for name, (expected_size, expected_hash) in WEIGHTS.items():
        path = directory / name
        before = path.stat()
        if before.st_size != expected_size:
            raise SystemExit(f"权重大小不符：{name}")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        if digest.hexdigest() != expected_hash or (before.st_size, before.st_mtime_ns) != (
            after.st_size,
            after.st_mtime_ns,
        ):
            raise SystemExit(f"权重校验失败或校验期间发生改变：{name}")
        verified["weights"][name] = {
            "size": expected_size,
            "sha256": expected_hash,
            "mtime_ns": after.st_mtime_ns,
        }
        print(f"已校验：{name}", flush=True)
    if __package__:
        from .qwen_checkpoint_compat import ensure_pinned_score_head
    else:
        from qwen_checkpoint_compat import ensure_pinned_score_head

    ensure_pinned_score_head(directory)
    if not marker.exists():
        marker.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8")
    (directory / ".research-agent-verified.json").write_text(
        json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _validate_checkpoint(str(directory))
    print("模型权重和重排配置已完成离线校验。", flush=True)


if __name__ == "__main__":
    main()
