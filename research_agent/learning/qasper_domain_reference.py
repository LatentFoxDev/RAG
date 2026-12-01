"""Freeze a hybrid candidate pool for held-out papers inside QASPER train."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from research_agent.local_embeddings import WEIGHT_SHA256

from .qasper_diagnose import digest
from .qasper_hybrid_ce_study import sha256_file
from .qasper_late_chunking import rrf
from .qasper_rerank import fingerprint, load_bundle


def freeze(
    bundle: Path, dataset_dir: Path, training_pairs: Path, model_dir: Path, output: Path, batch: int
) -> dict:
    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available() or batch < 1:
        raise ValueError("需要可用 GPU 和正的编码批量")
    summary, corpus, queries, _ = load_bundle(bundle, dataset_dir)
    if summary["split"] != "train":
        raise ValueError("内部保留实验只能读取 QASPER train")
    pairs = [json.loads(line) for line in training_pairs.read_text(encoding="utf-8").splitlines() if line]
    split_papers = {
        split: {row["positive"]["metadata"]["paper_id"] for row in pairs if row["split"] == split}
        for split in ("train", "val", "test")
    }
    if any(
        split_papers[a] & split_papers[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("内部划分的论文有重叠")
    heldout = {row["query_id"] for row in pairs if row["split"] == "test"}
    selected = sorted((row for row in queries if row["query_id"] in heldout), key=lambda row: row["query_id"])
    if len(selected) != len(heldout) or any(not row["eligible_for_primary_summary"] for row in selected):
        raise ValueError("内部保留问题与固定诊断语料不一致")
    model_hashes = {
        name: sha256_file(model_dir / name)
        for name in ("model.safetensors", "tokenizer.json", "config.json", "sentence_bert_config.json")
    }
    if model_hashes["model.safetensors"] != WEIGHT_SHA256:
        raise ValueError("MiniLM 不是原项目固定的预训练权重")
    protocol = {
        "split": "paper-disjoint heldout subset of QASPER official train; not official test",
        "source_dataset_sha256": summary["dataset_sha256"],
        "bundle_summary_sha256": sha256_file(bundle / "summary.json"),
        "training_pairs_sha256": sha256_file(training_pairs),
        "query_ids_sha256": fingerprint(sorted(heldout)),
        "papers": len(split_papers["test"]),
        "questions": len(selected),
        "model_sha256": model_hashes,
        "embedding_input": "title_newline_chunk_text",
        "embedding_max_tokens": 128,
        "normalization": True,
        "candidate_limit": 50,
        "rrf_k": 60,
        "limitations": [
            "holdout questions were selected for mapped textual evidence and safe weak-negative construction",
            "same-paper retrieval only; no new human relevance labels; no QA accuracy",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    encoder = SentenceTransformer(
        str(model_dir.resolve()), device="cuda", local_files_only=True, trust_remote_code=False
    )
    if encoder.max_seq_length != 128:
        raise ValueError("MiniLM 输入截断长度不匹配")
    paper_chunks, paper_queries = defaultdict(list), defaultdict(list)
    for item in corpus.values():
        if item["document_id"] in split_papers["test"]:
            paper_chunks[item["document_id"]].append(item)
    for row in selected:
        paper_queries[row["paper_id"]].append(row)
    started = time.perf_counter()
    records = []
    for number, paper_id in enumerate(sorted(paper_queries), 1):
        chunks, items = paper_chunks[paper_id], paper_queries[paper_id]
        vectors = encoder.encode(
            [chunk["title"] + "\n" + chunk["text"] for chunk in chunks],
            batch_size=batch,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        qvectors = encoder.encode(
            [item["question"] for item in items],
            batch_size=batch,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        similarities = (qvectors @ vectors.T).cpu().numpy()
        for i, item in enumerate(items):
            dense = sorted(
                range(len(chunks)), key=lambda index: (-float(similarities[i, index]), chunks[index]["id"])
            )[:50]
            ranked = rrf(
                [entry["chunk_id"] for entry in item["candidates"]], [chunks[index]["id"] for index in dense]
            )
            records.append({"paper_id": paper_id, "query_id": item["query_id"], "candidate_ids": ranked})
        if number % 10 == 0 or number == len(paper_queries):
            print(f"已冻结 {number}/{len(paper_queries)} 篇论文的候选", flush=True)
    records.sort(key=lambda row: row["query_id"])
    if {row["query_id"] for row in records} != heldout:
        raise ValueError("内部保留候选不完整")
    with (output / "candidates.jsonl").open("x", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    result = {
        "questions": len(records),
        "candidate_file_sha256": sha256_file(output / "candidates.jsonl"),
        "protocol_sha256": fingerprint(protocol),
        "seconds": round(time.perf_counter() - started, 3),
        "script_sha256": digest(Path(__file__).read_bytes()),
    }
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "dataset-dir", "training-pairs", "model-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    print(
        json.dumps(
            freeze(
                args.bundle, args.dataset_dir, args.training_pairs, args.model_dir, args.output, args.batch
            )
        )
    )


if __name__ == "__main__":
    main()
