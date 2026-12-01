"""Download a pinned Qwen3-VL 2B reranker without overwriting existing files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import getproxies, urlopen

from research_agent.config import ROOT

REPO = "Qwen/Qwen3-VL-Reranker-2B"
REVISION = "4bd860ac4f15ad1897a214615cccc700f8f71818"
WEIGHT_SHA256 = "466ec01961061e9d7f804b4fb1625fb6f406106cd1567e026096d4736fa9d5b9"
WEIGHT_SIZE = 4_255_140_312
DEFAULT_DIR = ROOT / "models" / "Qwen3-VL-Reranker-2B-4bd860ac"
SMALL_FILES = (
    "1_LogitScore/config.json",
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_blob_hash(payload: bytes) -> str:
    return hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()


def prepare_directory(directory: Path) -> None:
    identity = {"repo": REPO, "revision": REVISION}
    marker = directory / ".research-agent-download.json"
    if directory.exists() and not marker.is_file():
        raise ValueError("目标目录已存在且不是本脚本创建的目录，拒绝覆盖。")
    directory.mkdir(parents=True, exist_ok=True)
    if marker.exists():
        if json.loads(marker.read_text(encoding="utf-8")) != identity:
            raise ValueError("目标目录属于其他模型版本，拒绝覆盖。")
    else:
        with marker.open("x", encoding="utf-8") as stream:
            json.dump(identity, stream, ensure_ascii=False, indent=2)


def verify_small_file(path: Path, entry: dict) -> None:
    payload = path.read_bytes()
    if len(payload) != entry["size"]:
        raise ValueError(f"文件大小不符，未覆盖：{path.name}")
    lfs = entry.get("lfs")
    valid = (
        hashlib.sha256(payload).hexdigest() == lfs["sha256"]
        if lfs
        else git_blob_hash(payload) == entry["blobId"]
    )
    if not valid:
        raise ValueError(f"文件哈希不符，未覆盖：{path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并校验固定版本的 Qwen3-VL 2B 重排器")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    directory = args.model_dir.resolve()
    if args.verify_only and not (directory / ".research-agent-download.json").is_file():
        raise SystemExit("目录不是本脚本管理的模型目录。")
    prepare_directory(directory)

    api = f"https://huggingface.co/api/models/{REPO}/revision/{REVISION}?blobs=true"
    with urlopen(api, timeout=30) as response:
        metadata = json.load(response)
    if metadata.get("sha") != REVISION:
        raise SystemExit("模型版本与固定版本不符。")
    entries = {entry["rfilename"]: entry for entry in metadata["siblings"]}
    weight_entry = entries.get("model.safetensors", {})
    if weight_entry.get("size") != WEIGHT_SIZE or weight_entry.get("lfs", {}).get("sha256") != WEIGHT_SHA256:
        raise SystemExit("官方模型权重身份与固定校验值不符。")
    if any(name not in entries for name in SMALL_FILES):
        raise SystemExit("官方模型配置不完整。")

    weight = directory / "model.safetensors"
    partial = directory / "model.safetensors.part"
    needed = (
        0 if weight.exists() else max(0, WEIGHT_SIZE - (partial.stat().st_size if partial.exists() else 0))
    )
    if not args.verify_only and shutil.disk_usage(directory).free < needed + 500_000_000:
        raise SystemExit("可用磁盘空间不足，已保留已有数据。")
    for name in SMALL_FILES:
        path = directory / name
        if not path.is_file() and not args.verify_only:
            with urlopen(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}", timeout=60) as response:
                payload = response.read(entries[name]["size"] + 1)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(payload)
        verify_small_file(path, entries[name])
    print("模型配置已校验。", flush=True)

    if not weight.exists() and not args.verify_only:
        if partial.exists() and partial.stat().st_size > WEIGHT_SIZE:
            raise SystemExit("已有下载片段超过官方文件大小，未覆盖。")
        if not partial.exists() or partial.stat().st_size < WEIGHT_SIZE:
            command = [
                "curl.exe",
                "--silent",
                "--show-error",
                "--fail",
                "--location",
                "--retry",
                "6",
                "--retry-delay",
                "2",
                "--connect-timeout",
                "30",
                "--max-time",
                "3600",
                "--continue-at",
                "-",
                "--output",
                str(partial),
                f"https://huggingface.co/{REPO}/resolve/{REVISION}/model.safetensors?download=true",
            ]
            # urllib also sees the Windows system proxy, which curl does not necessarily inherit.
            proxy = getproxies().get("https", "")
            parsed_proxy = urlsplit(proxy)
            if (
                proxy
                and parsed_proxy.scheme in ("http", "https")
                and not parsed_proxy.username
                and not parsed_proxy.password
            ):
                command[1:1] = ["--proxy", proxy]
            process = subprocess.Popen(command)
            while process.poll() is None:
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    size = partial.stat().st_size if partial.exists() else 0
                    print(f"权重下载进度：{size / 1e9:.2f} / {WEIGHT_SIZE / 1e9:.2f} GB", flush=True)
            if process.returncode:
                raise SystemExit("权重下载中断；已有片段已保留，可重新运行续传。")
        if partial.stat().st_size != WEIGHT_SIZE or sha256(partial) != WEIGHT_SHA256:
            raise SystemExit("下载权重校验失败，未覆盖已有文件。")
        # The destination was checked absent and this directory is managed by this script.
        os.rename(partial, weight)
    if not weight.is_file() or weight.stat().st_size != WEIGHT_SIZE or sha256(weight) != WEIGHT_SHA256:
        raise SystemExit("2B 权重不存在或哈希不符。")
    verified = {
        "repo": REPO,
        "revision": REVISION,
        "weights": {
            weight.name: {"size": WEIGHT_SIZE, "sha256": WEIGHT_SHA256, "mtime_ns": weight.stat().st_mtime_ns}
        },
    }
    (directory / ".research-agent-verified.json").write_text(
        json.dumps(verified, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    from research_agent.multimodal_reranker import _validate_checkpoint

    _validate_checkpoint(str(directory))
    print(f"2B 模型已下载并校验：{directory}", flush=True)


if __name__ == "__main__":
    main()
