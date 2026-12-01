"""Explicitly download and verify the pinned 8B reranker without replacing user files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from research_agent.config import ROOT

REPO = "Qwen/Qwen3-VL-Reranker-8B"
REVISION = "b212dc8c91a8164aef1ea2de9c1a867611e75c04"
DEFAULT_DIR = ROOT / "models" / "Qwen3-VL-Reranker-8B-b212dc8c"
RANGE_BYTES = 64 * 1024 * 1024


def download_ranges(directory, entry, endpoint, *, resolve=()):
    """Resume a shard in bounded HTTP ranges; final SHA-256 is verified by main."""
    if Path(entry.rfilename).name != entry.rfilename:
        raise ValueError("权重名称无效")
    path = directory / entry.rfilename
    offset = path.stat().st_size if path.exists() else 0
    if offset > entry.size:
        raise ValueError(f"现有权重超过预期大小：{entry.rfilename}")
    chunk = directory / f".{entry.rfilename}.range-download"
    while offset < entry.size:
        end = min(offset + RANGE_BYTES, entry.size) - 1
        url = f"{endpoint}/{REPO}/resolve/{REVISION}/{entry.rfilename}"
        command = [
            "curl",
            "--silent",
            "--show-error",
            "--location",
            "--fail",
            "--retry",
            "3",
            "--connect-timeout",
            "30",
            "--max-time",
            "240",
            "--range",
            f"{offset}-{end}",
            "--output",
            str(chunk),
            "--write-out",
            "%{http_code}",
            url,
        ]
        if resolve:
            command[1:1] = ["--noproxy", "*", *[part for item in resolve for part in ("--resolve", item)]]
        result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=300)
        if (
            result.returncode != 0
            or result.stdout.strip() != "206"
            or chunk.stat().st_size != end - offset + 1
        ):
            raise RuntimeError(f"分段下载未完成：{entry.rfilename}，保留已有数据，可重新运行续传。")
        with chunk.open("rb") as source, path.open("ab") as destination:
            shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
        chunk.unlink()
        offset = end + 1
        if offset == entry.size or (offset // RANGE_BYTES) % 8 == 0:
            print(f"{entry.rfilename}: {offset}/{entry.size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="下载并校验固定版本的 Qwen3-VL 8B 重排器")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_DIR)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="只校验已下载的权重，不重新下载")
    mode.add_argument("--range-endpoint", help="经指定 HTTPS 镜像分段续传权重，完成后按官方 SHA-256 校验")
    args = parser.parse_args()
    directory = args.model_dir.resolve()
    marker = directory / ".research-agent-download.json"
    identity = {"repo": REPO, "revision": REVISION}
    if directory.exists() and not marker.is_file():
        raise SystemExit("目标目录已存在且不是本脚本创建的目录；请换一个目录，已有文件不会被覆盖。")
    if marker.is_file() and json.loads(marker.read_text(encoding="utf-8")) != identity:
        raise SystemExit("目标目录属于其他模型版本，已停止。")
    directory.mkdir(parents=True, exist_ok=True)
    if not marker.exists():
        marker.write_text(json.dumps(identity, ensure_ascii=False, indent=2), encoding="utf-8")
    # Keep optional Hub cache on the same project volume rather than filling the system disk.
    os.environ.setdefault("HF_HOME", str(ROOT / "artifacts" / "huggingface-cache"))
    from huggingface_hub import HfApi, snapshot_download

    info = HfApi(endpoint="https://huggingface.co").model_info(
        REPO, revision=REVISION, files_metadata=True, token=False
    )
    weights = [entry for entry in info.siblings if entry.rfilename.endswith(".safetensors")]
    if not weights or any(entry.size is None or entry.lfs is None for entry in weights):
        raise SystemExit("无法获取模型权重完整性信息，已停止。")
    needed = sum(
        max(0, entry.size - (directory / entry.rfilename).stat().st_size)
        if (directory / entry.rfilename).exists()
        else entry.size
        for entry in weights
    )
    if not args.verify_only and shutil.disk_usage(directory).free < needed + 2_000_000_000:
        raise SystemExit("模型所在磁盘可用空间不足；保留现有文件，可更换目录后重试。")
    if not args.verify_only:
        snapshot_download(
            REPO,
            revision=REVISION,
            local_dir=directory,
            token=False,
            ignore_patterns=["*.bin", "*.pt", "*.py", *(["*.safetensors"] if args.range_endpoint else [])],
            max_workers=4,
        )
        if args.range_endpoint:
            endpoint = urlparse(args.range_endpoint)
            if (
                endpoint.scheme != "https"
                or not endpoint.hostname
                or endpoint.username
                or endpoint.password
                or (endpoint.query or endpoint.fragment or endpoint.path not in ("", "/"))
            ):
                raise SystemExit("分段下载地址必须是无凭据的 HTTPS 站点地址。")
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(
                    pool.map(
                        lambda entry: download_ranges(directory, entry, args.range_endpoint.rstrip("/")),
                        weights,
                    )
                )
    for entry in weights:
        path = directory / entry.rfilename
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if path.stat().st_size != entry.size or digest.hexdigest() != entry.lfs.sha256:
            raise SystemExit(f"权重校验失败：{entry.rfilename}；请检查目录后重新下载。")
        print(f"已校验：{entry.rfilename}", flush=True)
    if __package__:
        from .qwen_checkpoint_compat import ensure_pinned_score_head
    else:
        from qwen_checkpoint_compat import ensure_pinned_score_head

    ensure_pinned_score_head(directory)
    verified = {
        "repo": REPO,
        "revision": REVISION,
        "weights": {
            entry.rfilename: {
                "size": entry.size,
                "sha256": entry.lfs.sha256,
                "mtime_ns": (directory / entry.rfilename).stat().st_mtime_ns,
            }
            for entry in weights
        },
    }
    (directory / ".research-agent-verified.json").write_text(
        json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    from research_agent.multimodal_reranker import _validate_checkpoint

    _validate_checkpoint(str(directory))
    print(f"模型下载并校验完成：{directory}", flush=True)
    print("推理时不会自动下载模型；请按 docs/MULTIMODAL_RERANKER.md 配置。", flush=True)


if __name__ == "__main__":
    main()
