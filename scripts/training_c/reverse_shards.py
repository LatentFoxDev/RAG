"""与主进程使用相同的检索代码，从末尾处理独立分片，原子发布不覆盖现有结果。"""

import argparse
import hashlib
import os
from pathlib import Path

import retrieve
import torch
from resume_data import parse

root = Path("..").resolve()
private = root / "training_c" / "reverse"
read = retrieve.read
dump = retrieve.dump


def remaining(path):
    if path.name != "corpora.jsonl":
        return read(path)

    def reverse():
        for item in reversed(read(root / path.name)):
            i = item["shard"]
            if (root / "indexes" / str(i - 2)).exists():
                break
            yield item

    return reverse()


def link_once(src, dst, digest=None):
    try:
        os.link(src, dst)
    except FileExistsError:
        if digest and hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError(str(dst))


def publish(path, data):
    dump(path, data)
    if (root / "indexes" / str(data["shard"])).exists():
        return
    for source in data["sources"]:
        if source["kind"] == "page_image":
            image = Path("pages") / (source["image_sha256"] + ".png")
            link_once(private / image, root / image, source["image_sha256"])
    link_once(path, root / "retrieved" / path.name)


if __name__ == "__main__":
    private.mkdir()
    for name in ("papers.jsonl", "queries.jsonl", "pdf"):
        (private / name).symlink_to(root / name)
    torch.cuda.set_per_process_memory_fraction(0.42)
    retrieve.read = remaining
    retrieve.dump = publish
    retrieve.parse_document = parse
    retrieve.main(
        argparse.Namespace(
            work=private,
            reranker="/aiarena/gpfs/ResearchAgent-Qwen2B-SPIQA-20261104-v1/models/Qwen3-VL-Reranker-2B-4bd860ac",
            rerank_device="cuda:0",
        )
    )
