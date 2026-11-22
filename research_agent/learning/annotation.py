"""Offline, reproducible BM25 candidate annotation; never edits the input dataset."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import shutil
import tempfile
from pathlib import Path

from research_agent.learning.corpus import (
    RecordedEmbeddingClient,
    canonical_hash,
    load_corpus_dataset,
    read_json,
    read_jsonl,
)
from research_agent.retrieval import LexicalSnapshot, candidate_pool, rank_pool
from research_agent.semantic import EmbeddingCorpusSnapshot, embedding_identity, retrieve_pool


def make_sheet(dataset, *, split: str, limit: int) -> dict:
    if split not in {"train", "val", "test", "all"}:
        raise ValueError("split 必须是 train、val、test 或 all")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit 必须为 1 至 100 的整数")
    queries = dataset.select(None if split == "all" else split)
    if not queries:
        raise ValueError("指定划分没有问题")
    snapshot = LexicalSnapshot(dataset.chunks)
    rows = []
    for query in queries:
        pool = candidate_pool(query["query"], dataset.chunks, candidate_limit=limit, snapshot=snapshot)
        candidates = rank_pool(pool, limit, "bm25", None, limit)
        for rank, chunk in enumerate(candidates, 1):
            old = dataset.judgments[query["query_id"]].get(chunk["id"])
            rows.append(
                {
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "split": query["split"],
                    "rank": rank,
                    "chunk_id": chunk["id"],
                    "document_id": chunk["document_id"],
                    "title": chunk["title"],
                    "locator": chunk["locator"],
                    "text": chunk["text"],
                    "label": old,
                }
            )
    return {
        "schema_version": 1,
        "method": "bm25_full_corpus",
        "dataset_sha256": dataset.fingerprint,
        "corpus_sha256": dataset.corpus_fingerprint,
        "queries_sha256": canonical_hash(dataset.queries),
        "split": split,
        "limit": limit,
        "instructions": "人工只修改 label：null 表示未知，0 为已确认不相关，1–3 为相关程度。已有非空标签不能更改。",
        "candidates": rows,
    }


async def _mixed_sheet(dataset, *, split: str, limit: int, bundle: str | Path):
    # Reuse the BM25 builder's validation, labels, hashes and query ordering.
    template = make_sheet(dataset, split=split, limit=limit)
    client = RecordedEmbeddingClient(bundle)
    identity = embedding_identity(client)
    provenance = dict(client.provenance)
    rows = []
    snapshot = LexicalSnapshot(dataset.chunks)
    with tempfile.TemporaryDirectory(prefix="annotation-vectors-") as cache:
        vectors = EmbeddingCorpusSnapshot(dataset.chunks, client, cache)
        for query in dataset.select(None if split == "all" else split):
            pool = await retrieve_pool(
                query["query"],
                dataset.chunks,
                client,
                cache,
                candidate_limit=limit,
                snapshot=snapshot,
                embedding_snapshot=vectors,
            )
            # The pool is the deduplicated union of top-N per channel, not top-N
            # fused results: otherwise one method can hide the other's evidence.
            for position, chunk in enumerate(pool, 1):
                rows.append(
                    {
                        "query_id": query["query_id"],
                        "query": query["query"],
                        "split": query["split"],
                        "rank": position,
                        "chunk_id": chunk["id"],
                        "document_id": chunk["document_id"],
                        "title": chunk["title"],
                        "locator": chunk["locator"],
                        "text": chunk["text"],
                        "bm25_rank": chunk["bm25_rank"],
                        "semantic_rank": chunk["semantic_rank"],
                        "label": dataset.judgments[query["query_id"]].get(chunk["id"]),
                    }
                )
    if RecordedEmbeddingClient(bundle).provenance != provenance:
        raise ValueError("向量记录在生成候选期间变化，结果未定稿")
    template.update(
        schema_version=2,
        method="bm25_semantic_union",
        candidates=rows,
        embedding_identity=identity,
        embedding_provenance=provenance,
        rrf_k=60,
        instructions="人工只修改 label：null 表示未知，0 为已确认不相关，1–3 为相关程度。已有非空标签不能更改。rank 为 RRF 并集顺序，bm25_rank 和 semantic_rank 为各通道排名。",
    )
    return template


def _expected_sheet(dataset, *, split, limit, bundle=None):
    if bundle is None:
        return make_sheet(dataset, split=split, limit=limit)
    return asyncio.run(_mixed_sheet(dataset, split=split, limit=limit, bundle=bundle))


def export_sheet(dataset_dir: str | Path, output: str | Path, *, split: str, limit: int, bundle=None):
    dataset = load_corpus_dataset(dataset_dir)
    sheet = _expected_sheet(dataset, split=split, limit=limit, bundle=bundle)
    if load_corpus_dataset(dataset_dir).fingerprint != dataset.fingerprint:
        raise ValueError("导出期间数据集变化，结果未定稿")
    with Path(output).open("x", encoding="utf-8") as handle:
        json.dump(sheet, handle, ensure_ascii=False, allow_nan=False, indent=2)
        handle.write("\n")
    return {"candidate_count": len(sheet["candidates"]), "dataset_sha256": dataset.fingerprint}


def merge_sheet(dataset_dir: str | Path, sheet_path: str | Path, output_dir: str | Path, *, bundle=None):
    root = Path(dataset_dir)
    output = Path(output_dir)
    if output.exists():
        raise ValueError("输出路径已存在，不能覆盖")
    if not output.parent.is_dir():
        raise ValueError("输出目录的父目录不存在")
    dataset = load_corpus_dataset(root)
    sheet = read_json(Path(sheet_path))
    if not isinstance(sheet, dict) or (sheet.get("schema_version"), sheet.get("method")) not in {
        (1, "bm25_full_corpus"),
        (2, "bm25_semantic_union"),
    }:
        raise ValueError("标注文件格式或方法无效")
    if (sheet["schema_version"] == 2) != (bundle is not None):
        raise ValueError("多路候选必须使用导出时相同的向量记录；BM25 候选不可指定向量记录")
    if (
        sheet.get("dataset_sha256") != dataset.fingerprint
        or sheet.get("corpus_sha256") != dataset.corpus_fingerprint
    ):
        raise ValueError("数据集已变化，请重新导出候选")
    expected = _expected_sheet(dataset, split=sheet.get("split"), limit=sheet.get("limit"), bundle=bundle)
    if sheet["schema_version"] == 2 and any(
        sheet.get(key) != expected[key] for key in ("embedding_identity", "embedding_provenance", "rrf_k")
    ):
        raise ValueError("向量记录、模型或融合配置与导出时不一致")
    if sheet.get("queries_sha256") != expected["queries_sha256"]:
        raise ValueError("问题集已变化，请重新导出候选")
    candidates = sheet.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != len(expected["candidates"]):
        raise ValueError("候选数量变化，请勿删除或增加候选")
    expected_rows = {(r["query_id"], r["chunk_id"]): r for r in expected["candidates"]}
    received = set()
    new_labels = {}
    for row in candidates:
        if not isinstance(row, dict):
            raise ValueError("候选必须是 JSON 对象")
        key = (row.get("query_id"), row.get("chunk_id"))
        if key in received or key not in expected_rows:
            raise ValueError("候选重复或不属于原始召回结果")
        received.add(key)
        original = expected_rows[key]
        if set(row) != set(original) or any(row[k] != v for k, v in original.items() if k != "label"):
            raise ValueError("候选正文、位置或身份被修改；仅允许修改 label")
        label = row["label"]
        if label is not None and (
            isinstance(label, bool)
            or not isinstance(label, (int, float))
            or not math.isfinite(label)
            or not 0 <= label <= 3
        ):
            raise ValueError("label 必须为 null 或 0 至 3 的有限数值")
        if original["label"] is not None and label != original["label"]:
            raise ValueError("已有非空标签不能覆盖；请先人工处理冲突")
        new_labels[key] = label
    existing = read_jsonl(root / "qrels.jsonl")
    for row in existing:
        key = (row["query_id"], row["chunk_id"])
        if row["label"] is None and key in new_labels:
            row["label"] = new_labels[key]
    old_keys = {(r["query_id"], r["chunk_id"]) for r in existing}
    for (qid, cid), label in sorted(new_labels.items()):
        if (qid, cid) not in old_keys:
            existing.append({"query_id": qid, "chunk_id": cid, "label": label})
    with tempfile.TemporaryDirectory(prefix="annotation-stage-", dir=output.parent) as stage_dir:
        stage = Path(stage_dir) / "dataset"
        stage.mkdir()
        for name in ("corpus.jsonl", "queries.jsonl", "dataset.json"):
            source = root / name
            if source.exists():
                shutil.copyfile(source, stage / name)
        with (stage / "qrels.jsonl").open("x", encoding="utf-8") as handle:
            for row in existing:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if sheet["schema_version"] == 2:
            # Preserve the frozen model/bundle and original annotation identity
            # alongside the new dataset without exposing credentials or vectors.
            manifest = {
                "schema_version": 1,
                "annotation_sheet_sha256": canonical_hash(sheet),
                "source_dataset_sha256": sheet["dataset_sha256"],
                "source_corpus_sha256": sheet["corpus_sha256"],
                "queries_sha256": sheet["queries_sha256"],
                "method": sheet["method"],
                "split": sheet["split"],
                "limit": sheet["limit"],
                "rrf_k": sheet["rrf_k"],
                "embedding_identity": sheet["embedding_identity"],
                "embedding_provenance": sheet["embedding_provenance"],
            }
            with (stage / "annotation-manifest.json").open("x", encoding="utf-8") as handle:
                json.dump(manifest, handle, ensure_ascii=False, allow_nan=False, indent=2)
                handle.write("\n")
        merged = load_corpus_dataset(stage)  # Also rejects newly introduced group leakage.
        if load_corpus_dataset(root).fingerprint != dataset.fingerprint:
            raise ValueError("合并期间原数据集变化，结果未定稿")
        # Reserve the target directory atomically.  Checking exists() followed
        # by rename() is insufficient: POSIX rename may replace an empty
        # directory created by another process in between.
        try:
            output.mkdir()
        except FileExistsError as exc:
            raise ValueError("输出路径已存在，不能覆盖") from exc
        try:
            # Exclusive files never replace a concurrent writer. qrels is copied
            # last so a normally interrupted publication lacks a complete set.
            for name in (
                "corpus.jsonl",
                "queries.jsonl",
                "dataset.json",
                "annotation-manifest.json",
                "qrels.jsonl",
            ):
                source = stage / name
                if not source.exists():
                    continue
                with source.open("rb") as src, (output / name).open("xb") as dest:
                    shutil.copyfileobj(src, dest)
        except OSError as exc:
            # Keep the exclusively created directory for inspection; never
            # recursively delete a path another process might now have touched.
            raise ValueError("发布失败，输出目录可能不完整；请检查并选择新路径重试") from exc
    return {
        "candidates": len(candidates),
        "labeled_candidates": sum(v is not None for v in new_labels.values()),
        "unknown_candidates": sum(v is None for v in new_labels.values()),
        "dataset_sha256": merged.fingerprint,
    }


def main():
    parser = argparse.ArgumentParser(description="导出完整语料 BM25 候选并将人工标注合并到新数据集")
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export")
    export.add_argument("--dataset", required=True)
    export.add_argument("--output", required=True)
    export.add_argument("--split", choices=("train", "val", "test", "all"), default="train")
    export.add_argument("--limit", type=int, default=10)
    export.add_argument("--embedding-bundle", help="固定录制向量 JSON；启用 BM25 与语义候选并集")
    merge = sub.add_parser("merge")
    merge.add_argument("--dataset", required=True)
    merge.add_argument("--sheet", required=True)
    merge.add_argument("--output", required=True)
    merge.add_argument("--embedding-bundle", help="多路候选须提供导出时相同的向量记录")
    args = parser.parse_args()
    try:
        result = (
            export_sheet(
                args.dataset, args.output, split=args.split, limit=args.limit, bundle=args.embedding_bundle
            )
            if args.action == "export"
            else merge_sheet(args.dataset, args.sheet, args.output, bundle=args.embedding_bundle)
        )
    except (OSError, ValueError, TypeError, RuntimeError) as exc:
        parser.exit(2, f"标注操作失败：{exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
