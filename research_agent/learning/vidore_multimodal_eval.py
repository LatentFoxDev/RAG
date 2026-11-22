"""Fixed, reproducible page-retrieval comparison on ViDoRe V3 computer science.

The dataset's test split is used for exploratory measurement only, not tuning.
Input is the original dataset's page images and markdown, not platform PDF parsing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_agent.multimodal import CANDIDATE_LIMIT, RRF_K
from research_agent.retrieval import LexicalSnapshot
from research_agent.visual_encoder import VisualEncoder, normalize_vectors


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluate_ranked(ranking, gold, k):
    selected = ranking[:k]
    hits = sum(item in gold for item in selected)
    dcg = sum((2 ** gold.get(item, 0) - 1) / math.log2(rank + 2) for rank, item in enumerate(selected))
    ideal = sorted(gold.values(), reverse=True)[:k]
    idcg = sum((2**grade - 1) / math.log2(rank + 2) for rank, grade in enumerate(ideal))
    return {
        "hit": float(hits > 0),
        "recall": hits / len(gold),
        "all_judged": float(hits == len(gold)),
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def rrf_ranking(rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, page_id in enumerate(ranking[:CANDIDATE_LIMIT], 1):
            scores[page_id] += 1 / (RRF_K + rank)
    return sorted(scores, key=lambda page_id: (-scores[page_id], page_id))


def _summary(rows, metric):
    return float(np.mean([row[metric] for row in rows])) if rows else None


def run(dataset: Path, output: Path, model_dir: Path, device: str, language: str, batch_size: int):
    import pyarrow.parquet as pq

    if not 1 <= batch_size <= 4:
        raise ValueError("batch_size 必须为 1—4")
    files = sorted(dataset.glob("*/*.parquet"))
    if len(files) != 5:
        raise ValueError("数据集文件不完整，预期五个 parquet 文件。")
    encoder = VisualEncoder(model_dir, device)
    protocol = {
        "dataset": "vidore/vidore_v3_computer_science",
        "dataset_revision": "d5cc75883d92e294f0c0fc2662551c9708a06ebc",
        "file_sha256": {
            str(path.relative_to(dataset)).replace("\\", "/"): sha256_file(path) for path in files
        },
        "language": language,
        "model": encoder.identity,
        "device": encoder.device,
        "batch_size": batch_size,
        "candidate_limit": CANDIDATE_LIMIT,
        "rrf_k": RRF_K,
        "qrels": "score 1 critical partial, score 2 complete; unjudged treated as zero for metrics",
        "purpose": "exploratory test-set measurement; not an untouched test for subsequent tuning",
    }
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("输出目录已有不同实验协议；请使用新目录。")
    if not protocol_path.exists():
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    cache_path = output / "page-vectors.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["id"] in cache:
                raise ValueError("缓存中有重复页面")
            cache[row["id"]] = row
    records, visual_vectors = [], []
    image_start = time.perf_counter()
    generated = 0
    with cache_path.open("a", encoding="utf-8") as saved:
        for path in sorted((dataset / "corpus").glob("*.parquet")):
            table = pq.read_table(path)
            for batch in table.to_batches(max_chunksize=batch_size):
                items = batch.to_pylist()
                fresh = []
                for item in items:
                    item_id = str(item["corpus_id"])
                    image = item["image"]["bytes"]
                    image_sha = hashlib.sha256(image).hexdigest()
                    if item_id in cache and cache[item_id]["image_sha256"] != image_sha:
                        raise ValueError("缓存页面与数据集图片不一致")
                    if item_id not in cache:
                        fresh.append((item_id, image, image_sha))
                if fresh:
                    vectors = encoder.encode_images([item[1] for item in fresh])
                    for (item_id, _, image_sha), vector in zip(fresh, vectors, strict=True):
                        row = {"id": item_id, "image_sha256": image_sha, "vector": vector.tolist()}
                        saved.write(json.dumps(row, allow_nan=False) + "\n")
                        cache[item_id] = row
                    saved.flush()
                    generated += len(fresh)
                for item in items:
                    item_id = str(item["corpus_id"])
                    records.append(
                        {
                            "id": item_id,
                            "document_id": item["doc_id"],
                            "title": item["doc_id"],
                            "text": item["markdown"] or "",
                            "locator": f"page {item['page_number_in_doc'] + 1}",
                        }
                    )
                    visual_vectors.append(cache[item_id]["vector"])
                if generated and generated % 100 < batch_size:
                    print(f"已编码 {generated} 页", flush=True)
    if len({row["id"] for row in records}) != len(records):
        raise ValueError("语料存在重复页面 ID")
    image_elapsed = time.perf_counter() - image_start
    matrix = normalize_vectors(visual_vectors, len(records))
    # Empty markdown pages cannot enter lexical retrieval, but remain in the visual corpus.
    lexical_records = [record for record in records if record["text"].strip()]
    lexical_snapshot = LexicalSnapshot(lexical_records)
    questions = pq.read_table(next((dataset / "queries").glob("*.parquet"))).to_pylist()
    questions = [question for question in questions if question["language"] == language]
    qrels = pq.read_table(next((dataset / "qrels").glob("*.parquet"))).to_pylist()
    targets, types = defaultdict(dict), defaultdict(set)
    for row in qrels:
        if row["score"] not in (1, 2):
            raise ValueError("出现未定义的相关性等级")
        query_id, page_id = row["query_id"], str(row["corpus_id"])
        if page_id in targets[query_id] and targets[query_id][page_id] != row["score"]:
            raise ValueError("同一问题页面的标注等级互相冲突")
        targets[query_id][page_id] = row["score"]
        types[query_id].update(row["content_type"] or [])
    known_pages = {record["id"] for record in records}
    if not questions or any(
        not targets[q["query_id"]] or not set(targets[q["query_id"]]) <= known_pages for q in questions
    ):
        raise ValueError("查询缺少有效标注，或标注页面不属于当前语料")
    question_start = time.perf_counter()
    text_vectors, truncation = [], []
    for offset in range(0, len(questions), 16):
        query_batch = questions[offset : offset + 16]
        vectors, truncated = encoder.encode_texts([row["query"] for row in query_batch])
        text_vectors.extend(vectors)
        truncation.extend(truncated)
    question_encoding = time.perf_counter() - question_start
    per_question = []
    ranking_start = time.perf_counter()
    for question, vector, was_truncated in zip(questions, text_vectors, truncation, strict=True):
        lexical_scores, _ = lexical_snapshot.feature_rows(question["query"], lexical_records)
        lexical = sorted(
            (i for i, value in enumerate(lexical_scores) if value > 0),
            key=lambda i: (-lexical_scores[i], lexical_records[i]["id"]),
        )[:CANDIDATE_LIMIT]
        lex_ids = [lexical_records[i]["id"] for i in lexical]
        similarities = matrix @ vector
        order = sorted(range(len(records)), key=lambda i: (-float(similarities[i]), records[i]["id"]))
        visual_ids = [records[i]["id"] for i in order[:CANDIDATE_LIMIT]]
        rankings = {"lexical": lex_ids, "visual": visual_ids, "hybrid": rrf_ranking([lex_ids, visual_ids])}
        query_id = question["query_id"]
        measures = {}
        for method, ranking in rankings.items():
            for k in (1, 5, 10):
                for metric, value in evaluate_ranked(ranking, targets[query_id], k).items():
                    measures[f"{method}_{metric}@{k}"] = value
        per_question.append(
            {
                "query_id": query_id,
                "query": question["query"],
                "question_generator": question["query_generator"],
                "content_types": sorted(types[query_id]),
                "gold": targets[query_id],
                "visual_query_truncated": was_truncated,
                "rankings_top10": {method: ranking[:10] for method, ranking in rankings.items()},
                "metrics": measures,
            }
        )
    ranking_elapsed = time.perf_counter() - ranking_start
    subset = [
        row for row in per_question if set(row["content_types"]) & {"Table", "Chart", "Image", "Infographic"}
    ]
    keys = list(per_question[0]["metrics"])
    overall = {key: _summary([r["metrics"] for r in per_question], key) for key in keys}
    visual_subset = {key: _summary([r["metrics"] for r in subset], key) for key in keys}
    rng = np.random.default_rng(20261101)
    differences = np.asarray(
        [r["metrics"]["hybrid_ndcg@5"] - r["metrics"]["lexical_ndcg@5"] for r in per_question]
    )
    bootstrap = np.mean(rng.choice(differences, size=(2000, len(differences)), replace=True), axis=1)
    summary = {
        "pages": len(records),
        "pages_with_markdown": len(lexical_records),
        "documents": len({record["document_id"] for record in records}),
        "queries": len(questions),
        "visual_content_queries": len(subset),
        "truncated_queries": sum(truncation),
        "overall": overall,
        "visual_content_subset": visual_subset,
        "paired_hybrid_minus_lexical_ndcg@5": {
            "mean": float(differences.mean()),
            "bootstrap_95_percentile_query_resampling": [
                float(x) for x in np.quantile(bootstrap, [0.025, 0.975])
            ],
        },
        "timing_seconds": {
            "encode_pages_new_and_cache_read": image_elapsed,
            "pages_newly_encoded": generated,
            "encode_questions": question_encoding,
            "rank_all_questions": ranking_elapsed,
        },
        "max_gpu_memory_mb": (
            round(encoder.torch.cuda.max_memory_allocated() / 1024**2, 1)
            if encoder.device == "cuda"
            else None
        ),
    }
    (output / "per-query.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in per_question),
        encoding="utf-8",
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--language", default="english")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    run(args.dataset, args.output, args.model_dir, args.device, args.language, args.batch_size)


if __name__ == "__main__":
    main()
