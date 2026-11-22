"""Validate held-out retrieval code on dev examples only; never score the test set."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from research_agent.learning.epoch_validation import QasperEvidenceValidator
from research_agent.learning.qasper_diagnose import digest
from research_agent.learning.qasper_final_holdout import hybrid_ids, select_question
from research_agent.learning.qasper_rerank import read_json, read_rows
from research_agent.retrieval import LexicalSnapshot


def main() -> None:
    parser = argparse.ArgumentParser(description="只用开发集检查最终测试代码，不读取或评估测试集")
    for name in (
        "model",
        "embedding-model",
        "bundle",
        "dataset-dir",
        "reference",
        "tokenizer-json",
        "old-smoke",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError("检查需要恰好一张可见 GPU")
    validator = QasperEvidenceValidator(
        args.bundle, args.dataset_dir, args.reference, args.tokenizer_json, sample=8
    )
    records = {row["query_id"]: row for row in read_rows(args.old_smoke / "per-query.jsonl")}
    by_paper = defaultdict(list)
    for chunk in validator.corpus.values():
        by_paper[chunk["document_id"]].append(chunk)
    model = CrossEncoder(
        str(args.model),
        device="cuda",
        max_length=512,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    encoder = SentenceTransformer(
        str(args.embedding_model), device="cuda", local_files_only=True, trust_remote_code=False
    )
    if encoder.max_seq_length != 128:
        raise ValueError("向量模型长度与基线不同")
    for query in validator.queries:
        pid, qid = query["paper_id"], query["query_id"]
        chunks = by_paper[pid]
        paper = read_json(args.reference / "papers" / f"{digest(pid.encode())}.json")
        reference = next(row for row in paper["queries"] if row["query_id"] == qid)
        candidates = hybrid_ids(
            query["question"], chunks, reference["rankings"]["minilm"], LexicalSnapshot(chunks)
        )
        if candidates != validator.candidates[qid]:
            raise ValueError("最终评测的 BM25 + RRF 与开发基线候选不一致")
        choices = select_question(
            query["question"], chunks, candidates, model, model, validator.tokenizer.count, 2
        )
        expected = records[qid]["methods"]
        for old, new in (
            ("rrf_top8", "rrf"),
            ("ce_top8", "pretrained"),
            ("ce_top8", "selected"),
            ("ce_fill", "selected_fill"),
            ("lexical_mmr", "selected_mmr"),
            ("paragraph_bundle", "selected_bundle"),
        ):
            if (
                expected[old]["selected_ids"] != choices[new]["selected_ids"]
                or expected[old]["context_budget_units_used"] != choices[new]["context_budget_units_used"]
            ):
                raise ValueError(f"最终评测的 {new} 与开发基线不一致")
    example = validator.queries[0]
    with torch.inference_mode():
        vectors = encoder.encode(
            [example["question"], by_paper[example["paper_id"]][0]["text"]],
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
    if vectors.shape[0] != 2 or not bool(torch.isfinite(vectors).all()):
        raise ValueError("本地向量模型检查失败")
    if any(parameter.grad is not None for parameter in model.model.parameters()):
        raise RuntimeError("检查过程中意外出现梯度")
    print(
        json.dumps(
            {
                "test_data_accessed": False,
                "training_performed": False,
                "backward_performed": False,
                "dev_debug_questions": len(validator.queries),
                "same_candidates_and_selections": True,
                "dense_gpu_forward_passed": True,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
