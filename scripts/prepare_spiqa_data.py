"""Download a pinned subset of official SPIQA assets with resume and hash checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

ROOT = Path(__file__).resolve().parent.parent
REPO = "google/spiqa"
REVISION = "1774b71511f029b82089a069d75328f25fbf0705"
CHUNK = 8 * 1024 * 1024
FILES = {
    "train_val/SPIQA_train.json": (
        208891821,
        "sha256",
        "881a4643ec23c0eefd11daa640555c19244b8d25f1a6c7409f74c94c2d37cb3a",
    ),
    "train_val/SPIQA_val.json": (1676430, "git-sha1", "a238142f94ec3ce073eb00f6b9e9440ad56b0aa6"),
    "test-A/SPIQA_testA.json": (777983, "git-sha1", "085ba9d10d2c732f55173bbb6168b320c143ca16"),
    "test-B/SPIQA_testB.json": (3960153, "git-sha1", "3a52c453ccfa215a1a56972a55b545b292a34fdd"),
    "test-C/SPIQA_testC.json": (9293881, "git-sha1", "0ca19f048830e626ea94857ddc55eb9e9f0767ea"),
    "test-A/SPIQA_testA_Images.zip": (
        121333451,
        "sha256",
        "3000a3a125c59adc61398cf3b86e966eee4528c331902fadc1cb700c1e4fc263",
    ),
}


def file_digest(path: Path, kind: str) -> str:
    digest = hashlib.sha256() if kind == "sha256" else hashlib.sha1()  # Git blob identity, not security.
    if kind == "git-sha1":
        digest.update(f"blob {path.stat().st_size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid(path: Path, spec: tuple) -> bool:
    size, kind, expected = spec
    return path.is_file() and path.stat().st_size == size and file_digest(path, kind) == expected


def download(root: Path, name: str, spec: tuple) -> None:
    size, _, _ = spec
    target = root / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        if not valid(target, spec):
            raise RuntimeError(f"已有文件未通过校验，不覆盖：{name}")
        print(f"已校验：{name}", flush=True)
        return
    part = target.with_name(target.name + ".part")
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{quote(name, safe='/')}"
    session = requests.Session()
    attempts = 0
    while not part.exists() or part.stat().st_size < size:
        start = part.stat().st_size if part.exists() else 0
        if start > size:
            raise RuntimeError(f"断点文件超出预期大小：{name}")
        end = min(start + CHUNK, size) - 1
        try:
            with session.get(
                url, headers={"Range": f"bytes={start}-{end}"}, stream=True, timeout=(30, 120)
            ) as response:
                expected_range = f"bytes {start}-{end}/{size}"
                full_small = start == 0 and end == size - 1 and response.status_code == 200
                if not full_small and (
                    response.status_code != 206 or response.headers.get("Content-Range") != expected_range
                ):
                    raise RuntimeError(f"服务端未返回正确的分段：{name}")
                with part.open("ab") as out:
                    for block in response.iter_content(256 * 1024):
                        out.write(block)
            if part.stat().st_size != end + 1:
                raise RuntimeError(f"分段大小异常：{name}")
            attempts = 0
        except (requests.RequestException, RuntimeError) as exc:
            attempts += 1
            if attempts >= 5:
                raise RuntimeError(f"下载未完成，保留断点：{name}") from exc
            time.sleep(attempts * 2)
    if not valid(part, spec):
        raise RuntimeError(f"数据集哈希校验失败，已保留文件：{name}")
    part.rename(target)
    print(f"已下载并校验：{name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/datasets/spiqa-1774b715")
    parser.add_argument("--metadata-only", action="store_true")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    marker = root / ".research-agent-spiqa.json"
    identity = {"repo": REPO, "revision": REVISION}
    if root.exists() and not marker.is_file():
        raise SystemExit("目标目录已存在且不属于本下载任务，不会覆盖。")
    root.mkdir(parents=True, exist_ok=True)
    if marker.exists() and json.loads(marker.read_text(encoding="utf-8")) != identity:
        raise SystemExit("数据集版本不一致，不会覆盖。")
    if not marker.exists():
        marker.write_text(json.dumps(identity, indent=2), encoding="utf-8")
    selected = [
        (name, spec) for name, spec in FILES.items() if not (args.metadata_only and name.endswith(".zip"))
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda item: download(root, *item), selected))
    print("选定的 SPIQA 文件均已验证。", flush=True)


if __name__ == "__main__":
    main()
