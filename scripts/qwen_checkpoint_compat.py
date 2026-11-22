"""Repair a pinned upstream score-head directory mismatch without altering source files."""

from __future__ import annotations

import hashlib
from pathlib import Path

MODULES_GIT_SHA = "fe2b5c24cc5d370950dcb44c33503473a690419b"
HEAD_CONFIG_GIT_SHA = "d2c77fa4fc4e2bdba0fbd2caa97f7272f7c9e967"


def _git_blob_sha(payload: bytes) -> str:
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def ensure_pinned_score_head(directory: Path) -> None:
    """Create the referenced alias only for the exact known upstream configuration."""
    modules = (directory / "modules.json").read_bytes()
    original = (directory / "1_LogitScore" / "config.json").read_bytes()
    if _git_blob_sha(modules) != MODULES_GIT_SHA or _git_blob_sha(original) != HEAD_CONFIG_GIT_SHA:
        raise ValueError("模型重排配置与固定版本不符，拒绝自动调整。")
    target_dir = directory / "1_CausalScoreHead"
    target = target_dir / "config.json"
    if target.exists():
        if target.read_bytes() != original:
            raise ValueError("重排打分头目录已有不同内容，拒绝覆盖。")
        return
    target_dir.mkdir(exist_ok=True)
    with target.open("xb") as stream:
        stream.write(original)
