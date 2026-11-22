"""Explicitly download pinned local model files without overwriting existing directories."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from research_agent.colsmol_encoder import _identity
from research_agent.config import ROOT
from research_agent.visual_encoder import model_identity

MODELS = (
    (
        "google/siglip2-base-patch16-512",
        "a89f5c5093f902bf39d3cd4d81d2c09867f0724b",
        "siglip2-base-patch16-512-a89f5c50",
        "model.safetensors",
    ),
    (
        "vidore/colSmol-500M",
        "0aaa9726104ce485884c7b8faa8a58a72d5fdbe7",
        "colsmol-500m-0aaa9726",
        "adapter_model.safetensors",
    ),
    (
        "vidore/ColSmolVLM-Instruct-500M-base",
        "650243e9bf299a5a082841ed2907da8b0b9ce553",
        "colsmol-base-650243e9",
        "model.safetensors",
    ),
)


def prepare_download(repo, revision, directory: Path, required):
    marker = directory / ".research-agent-download.json"
    identity = {"repo": repo, "revision": revision}
    if directory.exists() and not marker.exists():
        if (directory / required).is_file():
            print(f"保留已有目录并在最后校验：{directory.name}")
            return
        raise ValueError(f"目录已存在但不是本脚本可续传的目录，请先检查：{directory}")
    directory.mkdir(parents=True, exist_ok=True)
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != identity:
        raise ValueError("下载目录与目标模型版本不一致。")
    if not marker.exists():
        marker.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    snapshot_download(
        repo_id=repo,
        revision=revision,
        local_dir=str(directory),
        ignore_patterns=["*.bin", "*.pt", "*.py"],
    )


def main():
    os.chdir(ROOT)
    models = ROOT / "models"
    for repo, revision, directory, required in MODELS:
        prepare_download(repo, revision, models / directory, required)
    original = models / "colsmol-500m-0aaa9726"
    local = models / "colsmol-500m-local-0aaa9726"
    base = models / "colsmol-base-650243e9"
    if not local.exists():
        shutil.copytree(
            original, local, ignore=shutil.ignore_patterns(".cache", ".research-agent-download.json")
        )
        path = local / "adapter_config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config["base_model_name_or_path"] = "models/colsmol-base-650243e9"
        path.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    model_identity(models / "siglip2-base-patch16-512-a89f5c50")
    _identity(local, base)
    print("已核验本地多模态模型；运行时不会自动下载权重。")


if __name__ == "__main__":
    main()
