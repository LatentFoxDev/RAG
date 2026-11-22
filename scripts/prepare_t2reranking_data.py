"""Download the pinned official C-MTEB T2Reranking dev file with SHA-256 verification."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

REVISION = "76631901a18387f85eaa53e5450019b87ad58ef9"
NAME = "dev-00000-of-00001-65d96bde8023d9b9.parquet"
SIZE = 120293598
SHA256 = "ceaf1ba1a4777dbb7aecad86fb8aa9cae7a678af6d711d5529c238e89bb6adff"
URL = f"https://huggingface.co/datasets/C-MTEB/T2Reranking/resolve/{REVISION}/data/{NAME}"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def download(root: Path) -> None:
    identity = {"dataset": "C-MTEB/T2Reranking", "revision": REVISION, "size": SIZE, "sha256": SHA256}
    marker = root / ".research-agent-t2reranking.json"
    if root.exists() and (not marker.exists() or json.loads(marker.read_text(encoding="utf-8")) != identity):
        raise ValueError("目录已存在且不属于这个数据下载任务")
    if not root.exists():
        root.mkdir(parents=True)
        marker.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    target, partial = root / NAME, root / (NAME + ".part")
    if target.exists():
        if target.stat().st_size != SIZE or digest(target) != SHA256:
            raise ValueError("已有数据未通过校验，不会覆盖")
        print("Existing T2Reranking data verified.", flush=True)
        return
    session = requests.Session()
    retries = 0
    while not partial.exists() or partial.stat().st_size < SIZE:
        start = partial.stat().st_size if partial.exists() else 0
        end = min(start + 8 * 1024 * 1024, SIZE) - 1
        try:
            with session.get(
                URL, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(30, 120)
            ) as response:
                if (
                    response.status_code != 206
                    or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}"
                ):
                    raise ValueError("数据源未返回预期的下载范围")
                with partial.open("ab") as stream:
                    for block in response.iter_content(256 * 1024):
                        stream.write(block)
            if partial.stat().st_size != end + 1:
                raise ValueError("分段下载大小不一致")
            retries = 0
            print(f"Downloaded {end + 1}/{SIZE} bytes", flush=True)
        except (requests.RequestException, ValueError) as exc:
            retries += 1
            if retries >= 5:
                raise RuntimeError("下载失败，保留现有断点") from exc
            time.sleep(retries * 2)
    if partial.stat().st_size != SIZE or digest(partial) != SHA256:
        raise ValueError("数据完整性校验失败，保留下载文件")
    partial.rename(target)
    print("T2Reranking data verified.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    download(args.output.resolve())


if __name__ == "__main__":
    main()
