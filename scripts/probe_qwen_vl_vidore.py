"""Small fixed-candidate ViDoRe pilot, not a held-out estimate of project quality."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image

from research_agent.config import ROOT, Settings
from research_agent.learning.vidore_multimodal_eval import evaluate_ranked
from research_agent.multimodal_reranker import RemoteQwenVLReranker

SEED = 20261102
SAMPLE_SIZE = 5
CANDIDATE_COUNT = 5
VISUAL_TYPES = {"Table", "Chart", "Image", "Infographic"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_queries(rows):
    eligible = [
        row
        for row in rows
        if set(row["content_types"]) & VISUAL_TYPES
        and len(row["rankings_top10"]["hybrid"]) >= CANDIDATE_COUNT
    ]
    if len(eligible) < SAMPLE_SIZE:
        raise ValueError("可用的视觉问题数量不足")
    return random.Random(SEED).sample(eligible, SAMPLE_SIZE)


def main():
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:18894")
    parser.add_argument("--model-label", required=True)
    args = parser.parse_args()
    # Reuse the production settings validator; the URL must refer to a local tunnel.
    url = Settings(_env_file=None, multimodal_reranker_url=args.server).multimodal_reranker_url
    reranker = RemoteQwenVLReranker(url, os.environ.get("RESEARCH_TEST_RERANKER_TOKEN", ""))
    dataset = ROOT / "data/datasets/vidore-v3-computer-science-d5cc7588"
    baseline = ROOT / "artifacts/vidore-multimodal-20261101-v1/per-query.jsonl"
    rows = [json.loads(line) for line in baseline.read_text(encoding="utf-8").splitlines() if line]
    selected = choose_queries(rows)
    needed = {str(page) for row in selected for page in row["rankings_top10"]["hybrid"][:CANDIDATE_COUNT]}
    pages = {}
    for path in sorted((dataset / "corpus").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=16, columns=["corpus_id", "doc_id", "markdown", "image"]
        ):
            for row in batch.to_pylist():
                page_id = str(row["corpus_id"])
                if page_id in needed:
                    raw = row["image"]["bytes"]
                    with Image.open(BytesIO(raw)) as image:
                        image.load()
                        rendered = image.convert("RGB")
                    rendered.thumbnail((1536, 1536))
                    pages[page_id] = {
                        "text": f"{row['doc_id']}\n{(row['markdown'] or '')[:4000]}",
                        "image": rendered,
                        "sha256": hashlib.sha256(raw).hexdigest(),
                    }
    if set(pages) != needed:
        raise ValueError("部分候选页面不在固定数据集中")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "purpose": "exploratory functional pilot; not an unbiased evaluation or tuning set",
        "model_label": args.model_label,
        "dataset": "vidore/vidore_v3_computer_science@d5cc75883d92e294f0c0fc2662551c9708a06ebc",
        "baseline_file_sha256": file_hash(baseline),
        "baseline": "saved historical BM25 + SigLIP RRF top five, not the current ColSmol pipeline",
        "sampling": {
            "seed": SEED,
            "queries": SAMPLE_SIZE,
            "candidate_count": CANDIDATE_COUNT,
            "content_types": sorted(VISUAL_TYPES),
        },
        "selected_query_ids": [row["query_id"] for row in selected],
        "input": "dataset page image resized to <=1536px and markdown first 4000 characters",
        "limitations": "previously examined test split; sparse qrels, unjudged treated as zero for metrics",
    }
    (args.output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    results = []
    started = perf_counter()
    with (args.output / "per-query.jsonl").open("x", encoding="utf-8") as saved:
        for row in selected:
            candidates = [str(item) for item in row["rankings_top10"]["hybrid"][:CANDIDATE_COUNT]]
            inputs = [{key: pages[page_id][key] for key in ("text", "image")} for page_id in candidates]
            scores = []
            query_started = perf_counter()
            for offset in range(0, len(inputs), 4):
                scores.extend(reranker.predict({"text": row["query"]}, inputs[offset : offset + 4]))
            if len(scores) != len(candidates) or any(
                isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score)
                for score in scores
            ):
                raise ValueError("远程重排结果无效")
            ranked = [
                item for _, item in sorted(zip(scores, candidates, strict=True), key=lambda pair: -pair[0])
            ]
            result = {
                "query_id": row["query_id"],
                "query": row["query"],
                "gold": row["gold"],
                "baseline": candidates,
                "reranked": ranked,
                "scores": dict(zip(candidates, scores, strict=True)),
                "image_sha256": {page_id: pages[page_id]["sha256"] for page_id in candidates},
                "baseline_metrics_at_5": evaluate_ranked(candidates, row["gold"], 5),
                "reranked_metrics_at_5": evaluate_ranked(ranked, row["gold"], 5),
                "baseline_hit_at_1": evaluate_ranked(candidates, row["gold"], 1)["hit"],
                "reranked_hit_at_1": evaluate_ranked(ranked, row["gold"], 1)["hit"],
                "elapsed_seconds": round(perf_counter() - query_started, 3),
            }
            saved.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
            saved.flush()
            results.append(result)
            print(f"已完成 {len(results)}/{SAMPLE_SIZE} 个问题", flush=True)
    summary = {
        "queries": len(results),
        "elapsed_seconds": round(perf_counter() - started, 3),
        "observed_model": reranker.identity,
        "baseline_hit_at_1": sum(row["baseline_hit_at_1"] for row in results) / len(results),
        "reranked_hit_at_1": sum(row["reranked_hit_at_1"] for row in results) / len(results),
        "baseline_ndcg_at_5": sum(row["baseline_metrics_at_5"]["ndcg"] for row in results) / len(results),
        "reranked_ndcg_at_5": sum(row["reranked_metrics_at_5"]["ndcg"] for row in results) / len(results),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
