"""Generate a tiny, explicitly artificial corpus for learning the full RAG pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def create_dataset(destination: str | Path):
    output = Path(destination)
    output.mkdir(parents=True, exist_ok=False)
    chunks, queries, judgments, vectors = [], [], [], {}

    def vector_for(text, values):
        vectors[hashlib.sha256(text.encode("utf-8")).hexdigest()] = values

    for index, split in enumerate(("train", "train", "val", "val", "test", "test")):
        topic = f"toy{index:02d}"
        question = f"教学构造 {topic} 用什么方法减少耗时"
        query_id = f"q-{topic}"
        queries.append({"query_id": query_id, "query": question, "split": split, "language": "zh"})
        basis = [float(dim == index) for dim in range(7)]
        vector_for(question, basis)
        for variant, text, label, strength in (
            ("relevant", f"教学构造 {topic} 假设使用缓存减少耗时。", 3, 1.0),
            ("negative", f"教学构造 {topic} 只说明耗时统计方法，没有提供减少耗时的措施。", 0, 0.2),
            ("unknown", f"教学构造 {topic} 还有待复核的补充材料。", None, 0.7),
        ):
            chunk_id = f"{topic}-{variant}"
            title = f"虚构教学资料 {topic} {variant}"
            chunks.append(
                {
                    "id": chunk_id,
                    "document_id": chunk_id,
                    "title": title,
                    "text": text,
                    "locator": "虚构教学片段",
                }
            )
            judgments.append({"query_id": query_id, "chunk_id": chunk_id, "label": label})
            embedding = [strength * value for value in basis]
            embedding[6] = 1 - strength
            vector_for(f"{title}\n{text}", embedding)
    for name, rows in (("corpus", chunks), ("queries", queries), ("qrels", judgments)):
        with (output / f"{name}.jsonl").open("x", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (output / "dataset.json").open("x", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "kind": "toy",
                    "description": "虚构教学示例；标签和向量均为构造，不代表真实论文或模型效果。",
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
    with (output / "vectors.json").open("x", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "kind": "test_fixture",
                    "endpoint": "https://teaching-fixture.invalid/v1/embeddings",
                    "model": "artificial-teaching-vectors",
                    "vectors": vectors,
                },
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        )
    return {"kind": "toy", "queries": len(queries), "chunks": len(chunks), "vectors": len(vectors)}


def main():
    parser = argparse.ArgumentParser(description="生成全流程教学用虚构语料和测试向量，不调用外部模型")
    parser.add_argument("--output", required=True, help="新的输出目录，不能已存在")
    args = parser.parse_args()
    try:
        result = create_dataset(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"教学数据生成失败：{exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
