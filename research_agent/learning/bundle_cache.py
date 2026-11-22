"""Export a frozen vector bundle from an existing validated cache, without network."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from research_agent.learning.corpus import load_corpus_dataset
from research_agent.semantic import AsyncEmbeddingClient, EmbeddingError, cached_embeddings


class CacheOnlyClient(AsyncEmbeddingClient):
    async def embed(self, texts):
        # Existing cache loader calls embed on cache misses. Refuse to fetch or
        # synthesize replacements so the result is a complete frozen snapshot.
        raise EmbeddingError(f"缓存缺少 {len(texts)} 条问题或片段向量，未联网也未输出结果")


def export_bundle(dataset_dir, cache_dir, output, *, endpoint, model, kind):
    if kind not in {"recorded", "test_fixture"}:
        raise ValueError("kind 必须由使用者显式声明为 recorded 或 test_fixture")
    if not isinstance(endpoint, str) or not endpoint.endswith("/embeddings"):
        raise ValueError("endpoint 必须是缓存使用的完整 /embeddings 地址")
    cache = Path(cache_dir)
    if not cache.is_dir():
        raise ValueError("缓存目录不存在")
    if Path(output).exists():
        raise ValueError("输出文件已存在，不能覆盖")
    client = CacheOnlyClient(endpoint[: -len("/embeddings")], model)
    dataset = load_corpus_dataset(dataset_dir)
    texts = list(
        dict.fromkeys(
            [q["query"] for q in dataset.queries]
            + [chunk["title"] + "\n" + chunk["text"] for chunk in dataset.chunks]
        )
    )
    vectors = asyncio.run(cached_embeddings(texts, client, cache))
    if len(vectors) != len(texts):
        raise ValueError("缓存向量数量不匹配")
    if load_corpus_dataset(dataset_dir).fingerprint != dataset.fingerprint:
        raise ValueError("数据集在读取缓存期间发生变化，未输出结果")
    frozen = {
        hashlib.sha256(text.encode("utf-8")).hexdigest(): vector
        for text, vector in zip(texts, vectors, strict=True)
    }
    bundle = {"kind": kind, "endpoint": client.endpoint, "model": client.model, "vectors": frozen}
    with Path(output).open("x", encoding="utf-8") as handle:
        json.dump(bundle, handle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        handle.write("\n")
    return {"kind": kind, "vectors": len(frozen), "dataset_sha256": dataset.fingerprint}


def main():
    parser = argparse.ArgumentParser(description="只读已有缓存，导出固定离线向量，不会联网")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--endpoint", required=True, help="缓存使用的完整 /embeddings 地址")
    parser.add_argument("--model", required=True)
    parser.add_argument("--kind", required=True, choices=("recorded", "test_fixture"))
    args = parser.parse_args()
    try:
        result = export_bundle(
            args.dataset,
            args.cache_dir,
            args.output,
            endpoint=args.endpoint,
            model=args.model,
            kind=args.kind,
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"缓存导出失败：{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
