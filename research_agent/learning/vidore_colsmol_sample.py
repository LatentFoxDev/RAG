"""Fixed 40-query / 400-page exploratory ColSmol comparison on ViDoRe V3."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from research_agent.colsmol_encoder import ColSmolEncoder, validate_multivector
from research_agent.learning.vidore_multimodal_eval import evaluate_ranked, sha256_file
from research_agent.retrieval import LexicalSnapshot
from research_agent.visual_encoder import VisualEncoder, normalize_vectors

SEED = 20261101


def run(dataset: Path, source_run: Path, output: Path, adapter: Path, base: Path, siglip: Path):
    import pyarrow.parquet as pq
    import torch

    source_protocol = json.loads((source_run / "protocol.json").read_text(encoding="utf-8"))
    corpus_paths = sorted((dataset / "corpus").glob("*.parquet"))
    queries_path = next((dataset / "queries").glob("*.parquet"))
    qrels_path = next((dataset / "qrels").glob("*.parquet"))
    for path in [*corpus_paths, queries_path, qrels_path]:
        key = str(path.relative_to(dataset)).replace("\\", "/")
        if sha256_file(path) != source_protocol["file_sha256"][key]:
            raise ValueError("输入数据与此前 ViDoRe 实验不一致")
    queries = pq.read_table(queries_path).to_pylist()
    english = sorted((q for q in queries if q["language"] == "english"), key=lambda q: q["query_id"])
    rng = random.Random(SEED)
    chosen_questions = sorted(rng.sample(english, 40), key=lambda q: q["query_id"])
    chosen_ids = {q["query_id"] for q in chosen_questions}
    gold = defaultdict(dict)
    for row in pq.read_table(qrels_path).to_pylist():
        if row["query_id"] in chosen_ids:
            gold[row["query_id"]][str(row["corpus_id"])] = row["score"]
    positives = {int(page_id) for values in gold.values() for page_id in values}
    corpus_metadata = []
    for path in corpus_paths:
        corpus_metadata.extend(pq.read_table(path, columns=["corpus_id", "doc_id", "markdown"]).to_pylist())
    all_page_ids = {item["corpus_id"] for item in corpus_metadata}
    if not positives <= all_page_ids or len(positives) > 400:
        raise ValueError("正例页面不完整或超过抽样语料大小")
    chosen_pages = positives | set(rng.sample(sorted(all_page_ids - positives), 400 - len(positives)))
    protocol = {
        "source_protocol_sha256": sha256_file(source_run / "protocol.json"),
        "dataset": source_protocol["dataset"],
        "dataset_revision": source_protocol["dataset_revision"],
        "seed": SEED,
        "queries": sorted(chosen_ids),
        "pages": sorted(chosen_pages),
        "positive_page_union": len(positives),
        "selection": "sample 40 English queries; include all their qrels and sample remaining pages to 400",
        "adapter_sha256": sha256_file(adapter / "adapter_model.safetensors"),
        "base_sha256": sha256_file(base / "model.safetensors"),
        "implementation_sha256": sha256_file(Path(__file__)),
        "note": "exploratory subset selected after prior test exploration; not a held-out final result",
    }
    output.mkdir(parents=True, exist_ok=True)
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
        raise ValueError("输出目录已有不同实验协议")
    if not protocol_path.exists():
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    cache = output / "colsmol-pages"
    cache.mkdir(exist_ok=True)
    pages = {}
    for path in corpus_paths:
        for batch in pq.read_table(path).to_batches(max_chunksize=32):
            for item in batch.to_pylist():
                if item["corpus_id"] in chosen_pages:
                    pages[str(item["corpus_id"])] = item
    if len(pages) != 400:
        raise ValueError("抽样页面数量不一致")
    page_ids = sorted(pages)
    started = time.perf_counter()
    model = ColSmolEncoder(adapter, base, "cuda")
    identity = model.identity
    vector_by_page = {}
    generated = 0
    for page_id in page_ids:
        image = pages[page_id]["image"]["bytes"]
        image_sha = hashlib.sha256(image).hexdigest()
        cache_path = cache / f"{page_id}.npz"
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as saved:
                if str(saved["image_sha"]) != image_sha or str(saved["model"]) != identity:
                    raise ValueError("页面向量缓存身份不一致")
                vector = validate_multivector(saved["vectors"])
        else:
            vector = model.encode_images([image])[0]
            np.savez_compressed(
                cache_path, vectors=vector.astype(np.float16), image_sha=image_sha, model=identity
            )
            generated += 1
        # The platform persists float16 vectors; evaluate that same representation.
        vector_by_page[page_id] = vector.astype(np.float16).astype(np.float32)
        if generated and generated % 50 == 0:
            print(f"ColSmol 页面向量已生成 {generated}/400", flush=True)
    query_vectors = [model.encode_query(q["query"]) for q in chosen_questions]
    advanced_scores = [
        model.maxsim(query, [vector_by_page[page_id] for page_id in page_ids]) for query in query_vectors
    ]
    advanced_seconds = time.perf_counter() - started
    advanced_peak = round(torch.cuda.max_memory_allocated() / 1024**2, 1)
    del model, vector_by_page, query_vectors
    torch.cuda.empty_cache()
    started = time.perf_counter()
    image_encoder = VisualEncoder(siglip, "cuda")
    image_vectors = []
    for offset in range(0, len(page_ids), 2):
        ids = page_ids[offset : offset + 2]
        image_vectors.extend(
            image_encoder.encode_images([pages[page_id]["image"]["bytes"] for page_id in ids])
        )
    image_matrix = normalize_vectors(image_vectors, len(page_ids))
    text_vectors, truncation = image_encoder.encode_texts([q["query"] for q in chosen_questions])
    image_seconds = time.perf_counter() - started
    records = [
        {
            "id": page_id,
            "document_id": pages[page_id]["doc_id"],
            "title": pages[page_id]["doc_id"],
            "text": pages[page_id]["markdown"] or "",
            "locator": page_id,
        }
        for page_id in page_ids
    ]
    lexical_records = [record for record in records if record["text"].strip()]
    snapshot = LexicalSnapshot(lexical_records)
    per_query = []
    for query, advanced, text_vector, was_truncated in zip(
        chosen_questions, advanced_scores, text_vectors, truncation, strict=True
    ):
        lexical_scores, _ = snapshot.feature_rows(query["query"], lexical_records)
        lexical_order = sorted(
            (i for i, value in enumerate(lexical_scores) if value > 0),
            key=lambda i: (-lexical_scores[i], lexical_records[i]["id"]),
        )
        lexical = [lexical_records[i]["id"] for i in lexical_order]
        image_scores = image_matrix @ text_vector
        image_order = sorted(range(len(page_ids)), key=lambda i: (-float(image_scores[i]), page_ids[i]))
        advanced_order = sorted(range(len(page_ids)), key=lambda i: (-advanced[i], page_ids[i]))
        ranks = {
            "bm25": lexical,
            "siglip": [page_ids[i] for i in image_order],
            "colsmol": [page_ids[i] for i in advanced_order],
        }
        metrics = {}
        for name, ranking in ranks.items():
            for k in (1, 5, 10):
                for metric, value in evaluate_ranked(ranking, gold[query["query_id"]], k).items():
                    metrics[f"{name}_{metric}@{k}"] = value
        per_query.append(
            {
                "query_id": query["query_id"],
                "query": query["query"],
                "gold": gold[query["query_id"]],
                "truncated_siglip": was_truncated,
                "top10": {name: rank[:10] for name, rank in ranks.items()},
                "metrics": metrics,
            }
        )
    metrics = {
        name: float(np.mean([row["metrics"][name] for row in per_query])) for name in per_query[0]["metrics"]
    }
    summary = {
        "pages": len(page_ids),
        "queries": len(chosen_questions),
        "documents": len({row["document_id"] for row in records}),
        "metrics": metrics,
        "truncated_siglip_queries": sum(truncation),
        "colsmol_identity": identity,
        "siglip_identity": image_encoder.identity,
        "colsmol_new_pages": generated,
        "colsmol_seconds_with_model_load_and_cache": advanced_seconds,
        "siglip_seconds_with_model_load": image_seconds,
        "colsmol_peak_gpu_allocated_mb": advanced_peak,
    }
    (output / "per-query.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in per_query),
        encoding="utf-8",
    )
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    for name in ("dataset", "source-run", "output", "adapter", "base", "siglip"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    run(args.dataset, args.source_run, args.output, args.adapter, args.base, args.siglip)


if __name__ == "__main__":
    main()
