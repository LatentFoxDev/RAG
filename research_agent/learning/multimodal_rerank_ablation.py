"""Reproducible page-level text/visual reranking placement experiment.

This is an offline research harness, not a change to serving defaults.  It uses
ViDoRe's supplied page images and markdown, rather than the PDF parser.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_agent.documents import chunk_text
from research_agent.retrieval import LexicalSnapshot, candidate_pool, rank_pool
from research_agent.unified_retrieval import fuse_results

DATASET_REVISION = "d5cc75883d92e294f0c0fc2662551c9708a06ebc"
ROUTE_LIMIT = 100
VISUAL_PRERANK_LIMIT = 20
FINAL_LIMIT = 20
RRF_K = 60
MAX_DOCUMENT_CHARS = 4000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError(f"重复问题记录：{path}")
    return rows


def ranked_metrics(ranking: list[str], gold: dict[str, int], k: int) -> dict[str, float]:
    """Standard incomplete-qrels metrics; zero here does not prove irrelevance."""
    if len(ranking) != len(set(ranking)):
        raise ValueError("页面排名含重复项")
    if not gold or any(grade <= 0 for grade in gold.values()):
        raise ValueError("每个问题需要至少一条正等级标注")
    selected = ranking[:k]
    hits = sum(page in gold for page in selected)
    dcg = sum((2 ** gold.get(page, 0) - 1) / math.log2(i + 2) for i, page in enumerate(selected))
    ideal = sorted(gold.values(), reverse=True)[:k]
    idcg = sum((2**grade - 1) / math.log2(i + 2) for i, grade in enumerate(ideal))
    first = next((i for i, page in enumerate(selected, 1) if page in gold), None)
    return {
        "hit": float(hits > 0),
        "recall": hits / len(gold),
        "ndcg": dcg / idcg,
        "mrr": 1 / first if first else 0.0,
    }


def rerank_prefix(items: list[dict], scores: list[float], count: int) -> list[dict]:
    """Rerank exactly the scored prefix, preserving the tail and stable ties."""
    n = min(count, len(items))
    if len(scores) != n or any(not math.isfinite(float(score)) for score in scores):
        raise ValueError("前置重排分数数量或内容有误")
    order = sorted(range(n), key=lambda i: (-float(scores[i]), i))
    return [items[i] for i in order] + items[n:]


def combine(text_chunks, pages, visual_pages):
    return fuse_results(text_chunks, pages, visual_pages, [], limit=FINAL_LIMIT)


def init(args) -> None:
    import pyarrow.parquet as pq

    output, dataset = args.output, args.dataset
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        raise ValueError("已有实验协议，请使用新实验目录")
    images = output / "page-images"
    images.mkdir(exist_ok=False)
    files = sorted(dataset.glob("*/*.parquet"))
    if len(files) != 5:
        raise ValueError("预期五个公开数据 parquet 文件")
    model_paths = {
        "text_embedding": args.embedding,
        "text_reranker": args.bge,
        "multimodal_reranker": args.qwen,
        "colsmol_adapter": args.adapter,
        "colsmol_base": args.base,
    }
    weight_names = {"colsmol_adapter": "adapter_model.safetensors"}
    hashes = {
        name: sha256_file(path / weight_names.get(name, "model.safetensors"))
        for name, path in model_paths.items()
    }
    protocol = {
        "purpose": "exploratory four-way page reranker placement ablation; no training or generation",
        "dataset": "vidore/vidore_v3_computer_science",
        "dataset_revision": DATASET_REVISION,
        "dataset_language": "english",
        "dataset_split": "test; previously explored, not a clean held-out test",
        "data_sha256": {str(p.relative_to(dataset)): sha256_file(p) for p in files},
        "model_weight_sha256": hashes,
        "implementation_sha256": sha256_file(Path(__file__)),
        "models": {k: str(v) for k, v in model_paths.items()},
        "chunk_size": 900,
        "chunk_overlap": 120,
        "embedding_max_tokens": 128,
        "text_candidate_depth": ROUTE_LIMIT,
        "visual_candidate_depth": ROUTE_LIMIT,
        "visual_prerank_prefix": VISUAL_PRERANK_LIMIT,
        "multimodal_rerank_depth": FINAL_LIMIT,
        "final_reporting_cutoffs": [1, 5, 10, 20],
        "rrf_k": RRF_K,
        "qwen_quantization": "nf4",
        "qwen_max_pixels": 600 * 600,
        "visual_prerank_input": "question text plus page image only",
        "final_rerank_input": "question text plus page image and title plus best matched text or page markdown",
        "variants": {
            "A": "hybrid text + ColSmol page -> RRF",
            "B": "A -> Qwen multimodal rerank",
            "C": "BGE(text top100) + ColSmol -> RRF -> Qwen",
            "D": "BGE(text top100) + Qwen(image-only, visual top20) -> RRF -> Qwen",
        },
        "qrels": "graded 1/2; unjudged scored as zero by standard ranking metrics, not verified negatives",
        "constraints": [
            "two textbooks, human and synthetic questions, public page images and markdown rather than PDF parsing",
            "English only",
            "no answer generation evaluation",
            "different fusion windows are a treatment effect",
        ],
    }
    write_json(protocol_path, protocol)
    pages, chunks, page_by_corpus = [], [], {}
    for path in sorted((dataset / "corpus").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16):
            for row in batch.to_pylist():
                cid, doc_id = int(row["corpus_id"]), str(row["doc_id"])
                page_number = int(row["page_number_in_doc"]) + 1
                page_id = f"{doc_id}:p{page_number}"
                if cid in page_by_corpus or page_id in page_by_corpus.values():
                    raise ValueError("页面 ID 或文档页码重复")
                page_by_corpus[cid] = page_id
                text = row["markdown"] or ""
                (images / f"{cid}.img").write_bytes(row["image"]["bytes"])
                page = {
                    "id": page_id,
                    "corpus_id": cid,
                    "document_id": doc_id,
                    "page_number": page_number,
                    "title": doc_id.replace("_", " "),
                    "locator": f"第 {page_number} 页",
                    "text": text,
                }
                pages.append(page)
                for i, chunk in enumerate(chunk_text(f"[第 {page_number} 页]\n{text}")):
                    chunks.append(
                        {"id": f"{cid:06d}:{i:04d}", "document_id": doc_id, "title": page["title"], **chunk}
                    )
    queries = pq.read_table(next((dataset / "queries").glob("*.parquet"))).to_pylist()
    queries = [row for row in queries if row["language"] == "english"]
    gold = defaultdict(dict)
    for row in pq.read_table(next((dataset / "qrels").glob("*.parquet"))).to_pylist():
        if row["score"] > 0:
            gold[int(row["query_id"])][page_by_corpus[int(row["corpus_id"])]] = int(row["score"])
    page_docs = {row["id"]: row["document_id"] for row in pages}
    selected = []
    for row in sorted(queries, key=lambda item: item["query_id"]):
        qid = int(row["query_id"])
        relevant = gold[qid]
        docs = sorted({page_docs[page] for page in relevant})
        if not relevant:
            raise ValueError(f"问题 {qid} 没有正标注")
        selected.append(
            {
                "query_id": qid,
                "query": row["query"],
                "gold": relevant,
                "source_documents": docs,
                "content_types": row["content_type"],
            }
        )
    if len(pages) != 1360 or len(selected) != 215:
        raise ValueError("公开语料的页面或英文问题数不符")
    write_json(output / "pages.json", pages)
    write_json(output / "chunks.json", chunks)
    write_json(output / "queries.json", selected)
    print(f"Prepared {len(pages)} pages, {len(chunks)} chunks, {len(selected)} questions", flush=True)


def text_candidates(args) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    from research_agent.neural_ranker import rerank_local

    root = args.output
    target = root / "text-candidates.jsonl"
    if target.exists():
        raise ValueError("文字候选已经存在，避免覆盖")
    pages, chunks, queries = (
        read_json(root / name) for name in ("pages.json", "chunks.json", "queries.json")
    )
    del pages
    torch.set_num_threads(4)
    encoder = SentenceTransformer(
        str(args.embedding), device="cuda", local_files_only=True, trust_remote_code=False
    )
    if encoder.max_seq_length != 128:
        raise ValueError("文字 embedding 与平台配置不一致")
    started = time.perf_counter()
    texts = [row["title"] + "\n" + row["text"] for row in chunks]
    vectors = encoder.encode(
        texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True
    )
    qvectors = encoder.encode(
        [row["query"] for row in queries],
        batch_size=64,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    embedding_seconds = time.perf_counter() - started
    truncated = 0
    for offset in range(0, len(texts), 256):
        tokenized = encoder.tokenizer(texts[offset : offset + 256], add_special_tokens=True, truncation=False)
        truncated += sum(len(ids) > 128 for ids in tokenized["input_ids"])
    del encoder, texts
    torch.cuda.empty_cache()
    snapshot = LexicalSnapshot(chunks)
    # Load and warm the actual local BGE cross encoder outside per-query timings.
    rerank_local(queries[0]["query"], chunks[:2], str(args.bge), 2, "cuda")
    with target.open("x", encoding="utf-8") as stream:
        for index, query in enumerate(queries):
            t0 = time.perf_counter()
            similarity = np.clip(vectors @ qvectors[index], -1, 1).astype(float).tolist()
            pool = candidate_pool(
                query["query"],
                chunks,
                similarity,
                candidate_limit=ROUTE_LIMIT,
                rrf_k=RRF_K,
                snapshot=snapshot,
            )
            raw = rank_pool(pool, ROUTE_LIMIT, "rrf")
            retrieval_seconds = time.perf_counter() - t0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            ranked = rerank_local(query["query"], raw, str(args.bge), len(raw), "cuda")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            row = {
                "query_id": query["query_id"],
                "raw": raw,
                "bge": ranked,
                "retrieval_seconds": retrieval_seconds,
                "bge_seconds": elapsed,
            }
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if (index + 1) % 10 == 0 or index + 1 == len(queries):
                print(f"Text/BGE candidates: {index + 1}/{len(queries)}", flush=True)
    write_json(
        root / "text-summary.json",
        {
            "questions": len(queries),
            "chunks": len(chunks),
            "embedding_setup_seconds": embedding_seconds,
            "embedding_truncated_chunks": truncated,
        },
    )


def visual_candidates(args) -> None:
    import torch

    from research_agent.colsmol_encoder import ColSmolEncoder

    root = args.output
    target = root / "visual-candidates.jsonl"
    if target.exists():
        raise ValueError("视觉候选已经存在，避免覆盖")
    pages, queries = (read_json(root / name) for name in ("pages.json", "queries.json"))
    cache = root / "visual-vectors"
    cache.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    encoder = ColSmolEncoder(args.adapter, args.base, "cuda")
    vectors = []
    for index, page in enumerate(pages):
        vector_path = cache / f"{page['corpus_id']}.npz"
        image = (root / "page-images" / f"{page['corpus_id']}.img").read_bytes()
        image_hash = hashlib.sha256(image).hexdigest()
        if vector_path.exists():
            with np.load(vector_path, allow_pickle=False) as stored:
                if str(stored["image_sha256"]) != image_hash or str(stored["model"]) != encoder.identity:
                    raise ValueError("视觉索引缓存指纹不匹配")
                value = stored["vector"].astype(np.float32)
        else:
            value = encoder.encode_images([image])[0].astype(np.float16)
            np.savez_compressed(vector_path, vector=value, image_sha256=image_hash, model=encoder.identity)
            value = value.astype(np.float32)
        vectors.append(value)
        if (index + 1) % 50 == 0 or index + 1 == len(pages):
            print(f"ColSmol indexed pages: {index + 1}/{len(pages)}", flush=True)
    indexing_seconds = time.perf_counter() - t0
    with target.open("x", encoding="utf-8") as stream:
        for index, query in enumerate(queries):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            vector = encoder.encode_query(query["query"])
            scores = encoder.maxsim(vector, vectors)
            order = sorted(range(len(pages)), key=lambda i: (-scores[i], pages[i]["id"]))[:ROUTE_LIMIT]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - t0
            row = {
                "query_id": query["query_id"],
                "raw": [{"id": pages[i]["id"], "score": scores[i]} for i in order],
                "visual_seconds": elapsed,
            }
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            if (index + 1) % 25 == 0 or index + 1 == len(queries):
                print(f"ColSmol queries: {index + 1}/{len(queries)}", flush=True)
    write_json(
        root / "visual-summary.json",
        {
            "pages": len(pages),
            "questions": len(queries),
            "identity": encoder.identity,
            "indexing_seconds": indexing_seconds,
        },
    )


def score(args) -> None:
    import torch
    from PIL import Image

    from research_agent.multimodal_reranker import QwenVLReranker

    root = args.output
    pages = read_json(root / "pages.json")
    page_map = {page["id"]: page for page in pages}
    queries = [q for q in read_json(root / "queries.json") if q["query_id"] % args.shards == args.shard]
    text = {r["query_id"]: r for r in read_jsonl(root / "text-candidates.jsonl")}
    visual = {r["query_id"]: r for r in read_jsonl(root / "visual-candidates.jsonl")}
    if set(text) != set(visual) or not {q["query_id"] for q in queries} <= set(text):
        raise ValueError("两条路线的候选缺失或不一致")
    target = root / f"results-shard-{args.shard}.jsonl"
    finished = {row["query_id"] for row in read_jsonl(target)}
    if not finished <= {q["query_id"] for q in queries}:
        raise ValueError("分片已有其他问题")
    torch.set_num_threads(4)
    reranker = QwenVLReranker(str(args.qwen), device="cuda", batch_size=1, quantization="nf4")
    # Include a real page in the warm-up, but never use its score as evaluation data.
    first_page = pages[0]
    with Image.open(root / "page-images" / f"{first_page['corpus_id']}.img") as im:
        reranker.predict({"text": "warm up"}, [{"image": im.convert("RGB"), "text": "warm up"}])
    print(f"Qwen ready; shard={args.shard}, pending={len(queries) - len(finished)}", flush=True)
    with target.open("a", encoding="utf-8") as stream:
        for query in queries:
            qid = query["query_id"]
            if qid in finished:
                continue
            trow, vrow = text[qid], visual[qid]
            raw_visual = vrow["raw"]
            cache: dict[tuple[str, str | None], tuple[float, float]] = {}

            def evaluate(page_id: str, content: str | None):
                key = (page_id, content)
                if key not in cache:
                    page = page_map[page_id]
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    with Image.open(root / "page-images" / f"{page['corpus_id']}.img") as source:
                        document = {"image": source.convert("RGB")}
                    if content is not None:
                        document["text"] = content
                    value = float(reranker.predict({"text": query["query"]}, [document])[0])
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    if not math.isfinite(value):
                        raise ValueError("Qwen 返回非有限分数")
                    cache[key] = (value, elapsed)
                return cache[key]

            image_scores = [evaluate(item["id"], None)[0] for item in raw_visual[:VISUAL_PRERANK_LIMIT]]
            ordered_visual = rerank_prefix(raw_visual, image_scores, VISUAL_PRERANK_LIMIT)
            fused_a = combine(trow["raw"], pages, raw_visual)
            fused_c = combine(trow["bge"], pages, raw_visual)
            fused_d = combine(trow["bge"], pages, ordered_visual)

            def rerank_fused(items):
                scored = []
                for index, item in enumerate(items):
                    if item["kind"] != "page":
                        raise ValueError("此页级实验应只出现可映射页面")
                    page = page_map[item["id"]]
                    text_value = item.get("quote") or page.get("text", "")
                    content = f"{item.get('title', '')[:500]}\n{text_value[:MAX_DOCUMENT_CHARS]}"
                    value, elapsed = evaluate(item["id"], content)
                    scored.append(
                        {"id": item["id"], "score": value, "pre_rank": index + 1, "seconds": elapsed}
                    )
                return sorted(scored, key=lambda item: (-item["score"], item["pre_rank"]))

            ranked_b, ranked_c, ranked_d = map(rerank_fused, (fused_a, fused_c, fused_d))
            ranked = {
                "A": [item["id"] for item in fused_a],
                "B": [item["id"] for item in ranked_b],
                "C": [item["id"] for item in ranked_c],
                "D": [item["id"] for item in ranked_d],
            }
            early_seconds = sum(evaluate(item["id"], None)[1] for item in raw_visual[:VISUAL_PRERANK_LIMIT])
            record = {
                "query_id": qid,
                "rankings": ranked,
                "fused_before_qwen": {
                    "A_B": [item["id"] for item in fused_a],
                    "C": [item["id"] for item in fused_c],
                    "D": [item["id"] for item in fused_d],
                },
                "rerank_details": {"B": ranked_b, "C": ranked_c, "D": ranked_d},
                "visual_prerank": [
                    {"id": row["id"], "score": s}
                    for row, s in zip(raw_visual[:VISUAL_PRERANK_LIMIT], image_scores, strict=True)
                ],
                "scored_unique_inputs": len(cache),
                "bge_seconds": trow["bge_seconds"],
                "visual_prerank_seconds": early_seconds,
                "estimated_rerank_seconds": {
                    "A": 0.0,
                    "B": sum(item["seconds"] for item in ranked_b),
                    "C": trow["bge_seconds"] + sum(item["seconds"] for item in ranked_c),
                    "D": trow["bge_seconds"] + early_seconds + sum(item["seconds"] for item in ranked_d),
                },
            }
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            finished.add(qid)
            print(
                f"Shard {args.shard}: {len(finished)}/{len(queries)}; qid={qid}; Qwen inputs={len(cache)}",
                flush=True,
            )


def analyze(args) -> None:
    root = args.output
    queries = {q["query_id"]: q for q in read_json(root / "queries.json")}
    pages = read_json(root / "pages.json")
    text = {r["query_id"]: r for r in read_jsonl(root / "text-candidates.jsonl")}
    visual = {r["query_id"]: r for r in read_jsonl(root / "visual-candidates.jsonl")}
    rows = [r for shard in range(args.shards) for r in read_jsonl(root / f"results-shard-{shard}.jsonl")]
    if len(rows) != len(queries) or {row["query_id"] for row in rows} != set(queries):
        raise ValueError(f"分片尚不完整：{len(rows)}/{len(queries)}")
    per_query = []
    for row in sorted(rows, key=lambda item: item["query_id"]):
        qid, ranking = row["query_id"], row["rankings"]
        q = queries[qid]
        metrics = {
            name: {
                f"{metric}@{k}": value
                for k in (1, 5, 10, 20)
                for metric, value in ranked_metrics(ids, q["gold"], k).items()
            }
            for name, ids in ranking.items()
        }
        text_ids = [item["id"] for item in fuse_results(text[qid]["raw"], pages, [], [], limit=ROUTE_LIMIT)]
        visual_ids = [item["id"] for item in visual[qid]["raw"]]
        stage_lists = {
            "text_100_mapped_to_pages": text_ids,
            "visual_100": visual_ids,
            "raw_union": list(dict.fromkeys(text_ids + visual_ids)),
            **{f"fused_{name}_20": ids for name, ids in row["fused_before_qwen"].items()},
        }
        stage = {
            name: ranked_metrics(ids, q["gold"], len(ids))["recall"] for name, ids in stage_lists.items()
        }
        per_query.append(
            {
                "query_id": qid,
                "source_documents": q["source_documents"],
                "content_types": q["content_types"],
                "metrics": metrics,
                "stage_recall": stage,
                "rerank_seconds_estimate": row["estimated_rerank_seconds"],
                "text_retrieval_seconds": text[qid]["retrieval_seconds"],
                "visual_retrieval_seconds": visual[qid]["visual_seconds"],
            }
        )
    write_json(root / "per-query-metrics.json", per_query)

    def summarize(group):
        return {
            variant: {
                metric: float(np.mean([row["metrics"][variant][metric] for row in group]))
                for metric in ("hit@1", "hit@5", "recall@5", "recall@20", "ndcg@5", "ndcg@10", "mrr@10")
            }
            for variant in "ABCD"
        }

    groups = {
        "all": per_query,
        "text_only_label": [r for r in per_query if set(r["content_types"]) == {"Text"}],
        "includes_nontext_label": [r for r in per_query if set(r["content_types"]) != {"Text"}],
    }
    for doc in sorted({doc for row in per_query for doc in row["source_documents"]}):
        groups[f"document:{doc}"] = [row for row in per_query if doc in row["source_documents"]]
    summary = {
        "count": len(per_query),
        "group_sizes": {k: len(v) for k, v in groups.items()},
        "metrics": {k: summarize(v) for k, v in groups.items() if v},
        "stage_recall": {
            key: float(np.mean([row["stage_recall"][key] for row in per_query]))
            for key in per_query[0]["stage_recall"]
        },
        "estimated_rerank_seconds": {
            v: {
                "mean": float(np.mean([r["rerank_seconds_estimate"][v] for r in per_query])),
                "p50": float(np.percentile([r["rerank_seconds_estimate"][v] for r in per_query], 50)),
                "p95": float(np.percentile([r["rerank_seconds_estimate"][v] for r in per_query], 95)),
            }
            for v in "ABCD"
        },
        "latency_note": "sum of separately measured warm per-pair GPU wall times plus BGE time; "
        "not an end-to-end service benchmark",
        "uncertainty_note": "paired question bootstrap is conditional on the two books and not document-generalization CI",
    }
    rng = np.random.default_rng(20261105)
    deltas = {}
    for left, right in (("B", "A"), ("C", "B"), ("D", "C")):
        for metric in ("ndcg@5", "hit@5", "recall@20"):
            delta = np.array([r["metrics"][left][metric] - r["metrics"][right][metric] for r in per_query])
            samples = np.mean(delta[rng.integers(0, len(delta), size=(10000, len(delta)))], axis=1)
            deltas[f"{left}-{right}:{metric}"] = {
                "mean": float(delta.mean()),
                "question_bootstrap_95": [float(v) for v in np.percentile(samples, [2.5, 97.5])],
                "improved": int((delta > 0).sum()),
                "unchanged": int((delta == 0).sum()),
                "worsened": int((delta < 0).sum()),
            }
    summary["paired_differences"] = deltas
    write_json(root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("init", "text", "visual", "score", "analyze"))
    for name in ("output", "dataset", "embedding", "bge", "qwen", "adapter", "base"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if args.shards < 1 or not 0 <= args.shard < args.shards:
        parser.error("无效分片")
    {"init": init, "text": text_candidates, "visual": visual_candidates, "score": score, "analyze": analyze}[
        args.phase
    ](args)


if __name__ == "__main__":
    main()
