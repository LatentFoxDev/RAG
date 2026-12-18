"""在独立工作目录构造中段分片，仅发布已校验的结果。"""

import argparse

import reverse_shards as job
import torch

reverse = job.private
job.private = job.root / "training_c" / "middle"


def ahead(i):
    return not any((reverse / "indexes" / str(n)).exists() for n in range(i, i + 3))


def remaining(path):
    if path.name != "corpora.jsonl":
        return job.read(path)
    return (
        item
        for item in job.read(job.root / path.name)
        if 233 <= (i := item["shard"]) <= 243
        and ahead(i)
        and not (job.root / "indexes" / str(i - 2)).exists()
    )


def publish(path, data):
    job.publish(path, data)
    if ahead(data["shard"]) and (job.root / "retrieved" / path.name).exists():
        job.link_once(job.root / "retrieved" / path.name, reverse / "retrieved" / path.name)


if __name__ == "__main__":
    job.private.mkdir()
    for name in ("papers.jsonl", "queries.jsonl", "pdf"):
        (job.private / name).symlink_to(job.root / name)
    torch.cuda.set_per_process_memory_fraction(0.30)
    job.retrieve.read = remaining
    job.retrieve.dump = publish
    job.retrieve.parse_document = job.parse
    job.retrieve.main(
        argparse.Namespace(
            work=job.private,
            reranker="/aiarena/gpfs/ResearchAgent-Qwen2B-SPIQA-20261104-v1/models/Qwen3-VL-Reranker-2B-4bd860ac",
            rerank_device="cuda:0",
        )
    )
