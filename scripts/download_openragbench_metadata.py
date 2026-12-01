"""Download four pinned Open RAGBench metadata files without overwriting existing data."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVISION = "63f6b052ff83508b08e242db42263ee708815c26"
BASE = f"https://huggingface.co/datasets/vectara/open_ragbench/resolve/{REVISION}/pdf/arxiv"
FILES = {
    "answers.json": "002a68aab56b3459e40d210c7955c61e5c269a73",
    "pdf_urls.json": "d7e714cb48289609feb7f96075ae1780f1145400",
    "qrels.json": "c9b5dbd891ca742ae4d6e9076b4de80c77f7326b",
    "queries.json": "6d60a6576b7cdcdff25f7c9359ed0825aa770d13",
}
OUTPUT = ROOT / "data/datasets/open-ragbench-63f6b052"


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, expected in FILES.items():
        request = urllib.request.Request(f"{BASE}/{name}", headers={"User-Agent": "RAG-Evaluation/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = response.read(5_000_001)
        if len(payload) > 5_000_000 or git_blob_sha(payload) != expected:
            raise ValueError(f"数据文件过大或与固定 Git 对象哈希不一致：{name}")
        json.loads(payload)
        with (OUTPUT / name).open("xb") as stream:
            stream.write(payload)
        files[name] = {
            "bytes": len(payload),
            "git_blob_sha1": expected,
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    manifest = {
        "source": "https://huggingface.co/datasets/vectara/open_ragbench",
        "revision": REVISION,
        "declared_license": "CC-BY-NC-4.0",
        "scope": "only metadata; PDFs retain their own source rights",
        "files": files,
    }
    with (OUTPUT / "manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"status": "ok", "revision": REVISION, "files": files}, ensure_ascii=False))


if __name__ == "__main__":
    main()
