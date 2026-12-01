"""Evaluate frozen hybrid candidates on paper-heldout QASPER train questions."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .distributed_study import barrier, setup_cuda, shutdown
from .epoch_validation import predict_raw
from .qasper_diagnose import LocalTokenizer, budget_select, coverage
from .qasper_highlights import highlight_coverage, highlight_references
from .qasper_hybrid_ce_study import model_identity, sha256_file
from .qasper_rerank import fingerprint, load_bundle, paired_summary


def evaluate(args):
    import torch.distributed as dist
    from sentence_transformers import CrossEncoder

    rank, world, local = setup_cuda()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    barrier()
    summary, corpus, queries, paragraphs = load_bundle(args.bundle, args.dataset_dir)
    protocol = json.loads((args.reference / "protocol.json").read_text(encoding="utf-8"))
    reference_summary = json.loads((args.reference / "summary.json").read_text(encoding="utf-8"))
    candidate_path = args.reference / "candidates.jsonl"
    if (
        summary["split"] != "train"
        or protocol["source_dataset_sha256"] != summary["dataset_sha256"]
        or protocol["bundle_summary_sha256"] != sha256_file(args.bundle / "summary.json")
        or protocol["training_pairs_sha256"] != sha256_file(args.training_pairs)
        or reference_summary["protocol_sha256"] != fingerprint(protocol)
        or reference_summary["candidate_file_sha256"] != sha256_file(candidate_path)
    ):
        raise ValueError("内部保留候选与固定协议身份不一致")
    reference = [json.loads(line) for line in candidate_path.read_text(encoding="utf-8").splitlines() if line]
    query_map = {row["query_id"]: row for row in queries}
    pairs = [
        json.loads(line) for line in args.training_pairs.read_text(encoding="utf-8").splitlines() if line
    ]
    expected_ids = {row["query_id"] for row in pairs if row["split"] == "test"}
    if (
        len(reference) != len(expected_ids)
        or {row["query_id"] for row in reference} != expected_ids
        or protocol["query_ids_sha256"] != fingerprint(sorted(expected_ids))
    ):
        raise ValueError("内部保留问题不完整或重复")
    for row in reference:
        query = query_map[row["query_id"]]
        ids = row["candidate_ids"]
        if (
            row["paper_id"] != query["paper_id"]
            or not query["eligible_for_primary_summary"]
            or len(ids) != len(set(ids))
            or len(ids) > 50
            or any(cid not in corpus or corpus[cid]["document_id"] != row["paper_id"] for cid in ids)
        ):
            raise ValueError("内部保留候选重复、跨论文或与原始问题不符")
    tokenizer = LocalTokenizer(args.tokenizer_json, 128)
    if tokenizer.identity != summary["policy"]["tokenizer"]:
        raise ValueError("上下文预算 tokenizer 不匹配")
    source = json.loads((args.dataset_dir / "qasper-train-v0.3.json").read_text(encoding="utf-8"))
    qas = {qa["question_id"]: qa for paper in source.values() for qa in paper["qas"]}
    model = CrossEncoder(
        str(args.model),
        max_length=512,
        device=f"cuda:{local}",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    started = time.perf_counter()
    local_rows = []
    for index in range(rank, len(reference), world):
        frozen, query = reference[index], query_map[reference[index]["query_id"]]
        candidates = [corpus[cid] for cid in frozen["candidate_ids"]]
        scores = predict_raw(
            model, [(query["question"], c["title"] + "\n" + c["text"]) for c in candidates], args.batch_size
        )
        order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i]["id"]))
        ranked = [candidates[i] for i in order]
        refs = query["reference_sets"]
        h_refs, _ = highlight_references(qas[query["query_id"]], refs, paragraphs[frozen["paper_id"]])

        def result(items):
            selected, _, used = budget_select(items[:8], summary["policy"]["context_budget"], tokenizer.count)
            return {
                "context": coverage(refs, selected, paragraphs[frozen["paper_id"]]),
                "highlight": highlight_coverage(h_refs, selected, paragraphs[frozen["paper_id"]])
                if h_refs
                else None,
                "selected_ids": [item["id"] for item in selected],
                "context_budget_units_used": used,
            }

        local_rows.append(
            {
                "query_id": query["query_id"],
                "paper_id": frozen["paper_id"],
                "candidate_ids": frozen["candidate_ids"],
                "scores": scores,
                "eligible_for_primary_summary": True,
                "highlight_eligible": bool(h_refs),
                "rrf": result(candidates),
                "reranked": result(ranked),
            }
        )
    if dist.is_initialized():
        gathered = [None] * world
        dist.all_gather_object(gathered, local_rows)
        all_rows = [row for group in gathered for row in group]
    else:
        all_rows = local_rows
    by_id = {row["query_id"]: row for row in all_rows}
    if len(by_id) != len(reference) or set(by_id) != expected_ids:
        raise ValueError("内部保留评估结果不完整")
    ordered = [by_id[row["query_id"]] for row in reference]
    adapted = [
        {
            "paper_id": row["paper_id"],
            "eligible_for_primary_summary": True,
            "bm25": row["rrf"],
            "cross_encoder": row["reranked"],
        }
        for row in ordered
    ]
    highlights = [row for row in ordered if row["highlight_eligible"]]
    report = {
        "scope": "paper-heldout subset of official QASPER train, single-paper hybrid candidates; not official test",
        "model": model_identity(args.model),
        "questions": len(ordered),
        "papers": len({row["paper_id"] for row in ordered}),
        "reference_candidates_sha256": sha256_file(candidate_path),
        "training_pairs_sha256": sha256_file(args.training_pairs),
        "paragraph_complete": paired_summary(adapted),
        "highlight_complete": {
            "eligible": len(highlights),
            "rrf": sum(row["rrf"]["highlight"]["complete_any"] for row in highlights),
            "reranked": sum(row["reranked"]["highlight"]["complete_any"] for row in highlights),
        },
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }
    if any(not math.isfinite(score) for row in ordered for score in row["scores"]):
        raise ValueError("存在无效分数")
    if rank == 0:
        with (args.output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
            for row in ordered:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        report["per_query_sha256"] = sha256_file(args.output / "per-query.jsonl")
        (args.output / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    "model": str(args.model),
                    "questions": len(ordered),
                    "paragraph_complete": report["paragraph_complete"]["methods"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    barrier()
    shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "dataset-dir", "training-pairs", "reference", "tokenizer-json", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size 必须为正数")
    evaluate(args)


if __name__ == "__main__":
    main()
