"""Frozen-candidate, label-free reranking and evidence selection on QASPER dev.

This is an evaluation program, not a trainer. A trained checkpoint can later be
passed as --model-path without changing candidates, selection, or evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from research_agent.learning.distributed_study import barrier, layout, partition, setup_cuda, shutdown
from research_agent.learning.qasper_diagnose import (
    LocalTokenizer,
    budget_select,
    coverage,
    digest,
    render_context,
)
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_late_chunking import rrf
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, paired_summary, read_json
from research_agent.learning.qasper_select import MMR_LAMBDA, select_evidence

METHODS = ("rrf_top8", "ce_top8", "ce_fill", "lexical_mmr", "paragraph_bundle")


def sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fixed_hybrid(query: dict, reference: dict, corpus: dict, *, limit: int = 50, constant: int = 60) -> list:
    """Verify the cached candidate union without using evidence labels."""
    if reference["query_id"] != query["query_id"] or reference["paper_id"] != query["paper_id"]:
        raise ValueError("固定混合候选的问题或论文身份不一致")
    lexical = [c["chunk_id"] for c in query["candidates"]]
    dense = reference["rankings"]["minilm"]
    cached = reference["rankings"]["rrf_minilm"]
    for ids in (lexical, dense, cached):
        if len(ids) != len(set(ids)) or any(
            cid not in corpus or corpus[cid]["document_id"] != query["paper_id"] for cid in ids
        ):
            raise ValueError("候选含重复、未知或跨论文片段")
    rebuilt = rrf(lexical, dense, limit=limit, constant=constant)
    if cached != rebuilt:
        raise ValueError("混合候选与冻结 RRF 协议不一致")
    return cached


def score_ranking(ids: list, scores: list) -> list:
    if len(ids) != len(scores) or len(ids) != len(set(ids)):
        raise ValueError("重排分数与固定候选不一致")
    values = [float(score) for score in scores]
    if any(not math.isfinite(value) for value in values):
        raise ValueError("重排分数必须为有限数")
    return sorted(
        (dict(chunk_id=cid, score=score) for cid, score in zip(ids, values, strict=True)),
        key=lambda item: (-item["score"], item["chunk_id"]),
    )


def fill_ranked(chunks: list, budget: int, top_k: int, counter) -> dict:
    """Rank-order packing can skip an oversized item and keep filling to top_k."""
    selected, skipped, used = [], [], 0
    for chunk in chunks:
        if len(selected) >= top_k:
            break
        cost = counter(render_context([*selected, chunk]))
        if cost <= budget:
            selected.append(chunk)
            used = cost
        else:
            skipped.append(chunk["id"])
    return dict(
        selected_ids=[chunk["id"] for chunk in selected], context_budget_units_used=used, skipped=skipped
    )


def load_reference(reference_dir: Path, summary: dict, bundle: Path, queries: list, corpus: dict) -> tuple:
    protocol = read_json(reference_dir / "protocol.json")
    verification = read_json(reference_dir / "verification.json")
    result = read_json(reference_dir / "summary.json")
    if (
        protocol["dataset_sha256"] != summary["dataset_sha256"]
        or protocol["bundle_summary_sha256"] != sha256_file(bundle / "summary.json")
        or protocol["candidate_limit"] != 50
        or protocol["rrf_constant"] != 60
        or result["protocol_sha256"] != fingerprint(protocol)
        or verification["status"] != "passed"
        or verification["summary_sha256"] != sha256_file(reference_dir / "summary.json")
        or verification["questions"] != len(queries)
    ):
        raise ValueError("混合检索参考实验协议或校验记录不一致")
    grouped = defaultdict(list)
    for query in queries:
        grouped[query["paper_id"]].append(query)
    records, hashes = {}, {}
    for paper_id, paper_queries in sorted(grouped.items()):
        path = reference_dir / "papers" / f"{digest(paper_id.encode())}.json"
        paper = read_json(path)
        if paper["paper_id"] != paper_id or paper["protocol_sha256"] != fingerprint(protocol):
            raise ValueError("逐论文混合候选来源不一致")
        by_id = {row["query_id"]: row for row in paper["queries"]}
        if len(by_id) != len(paper["queries"]) or set(by_id) != {row["query_id"] for row in paper_queries}:
            raise ValueError("逐论文问题不完整或重复")
        for query in paper_queries:
            records[query["query_id"]] = fixed_hybrid(query, by_id[query["query_id"]], corpus)
        hashes[paper_id] = sha256_file(path)
    return records, fingerprint(hashes)


def model_identity(model_path: Path) -> dict:
    files = {}
    for name in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        path = model_path / name
        if not path.is_file():
            raise ValueError(f"缺少本地模型文件: {path}")
        files[name] = sha256_file(path)
    return dict(path=str(model_path.resolve()), files_sha256=files)


def aggregate(rows: list, metric: str, eligibility: str) -> dict:
    eligible = [row for row in rows if row[eligibility]]
    if not eligible:
        return {"eligible": 0, "methods": {}}
    methods = {}
    for method in METHODS:
        values = [row["methods"][method] for row in eligible]
        methods[method] = dict(
            complete_count=sum(value[metric]["complete_any"] for value in values),
            complete_rate=sum(value[metric]["complete_any"] for value in values) / len(values),
            mean_best_reference_fraction=sum(value[metric]["best_reference_fraction"] for value in values)
            / len(values),
            mean_context_units=sum(value["context_budget_units_used"] for value in values) / len(values),
        )
    return dict(eligible=len(eligible), methods=methods)


def paired(rows: list, before: str, after: str, metric: str, eligibility: str) -> dict | None:
    adapted = []
    for row in rows:
        adapted.append(
            dict(
                paper_id=row["paper_id"],
                eligible_for_primary_summary=row[eligibility],
                bm25={"context": row["methods"][before][metric], **row["methods"][before]},
                cross_encoder={"context": row["methods"][after][metric], **row["methods"][after]},
            )
        )
    return paired_summary(adapted) if any(row["eligible_for_primary_summary"] for row in adapted) else None


def run(args: argparse.Namespace) -> dict:
    import torch
    from sentence_transformers import CrossEncoder

    if args.batch_size < 1 or args.max_length < 8 or args.sample_questions < 0:
        raise ValueError("批量、长度或抽样数量无效")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 CUDA，但没有可见 GPU")
    rank, world, local = layout()
    if world > 1 and args.device != "cuda":
        raise ValueError("多进程评测需要 CUDA")
    if args.device == "cuda":
        rank, world, local = setup_cuda()
    summary, corpus, queries, paragraphs = load_bundle(args.bundle, args.dataset_dir)
    if summary["split"] != "dev":
        raise ValueError("本开发实验仅允许 QASPER dev，不能用于 test 选参")
    tokenizer = LocalTokenizer(args.tokenizer_json, 128)
    if tokenizer.identity != summary["policy"]["tokenizer"]:
        raise ValueError("上下文预算 tokenizer 与冻结基线不一致")
    candidate_ids, cache_digest = load_reference(args.reference, summary, args.bundle, queries, corpus)
    query_order = sorted(queries, key=lambda row: row["query_id"])
    if args.sample_questions:
        query_order = query_order[: args.sample_questions]
    source = read_json(args.dataset_dir / "qasper-dev-v0.3.json")
    qas = {qa["question_id"]: qa for paper in source.values() for qa in paper["qas"]}
    model_info = model_identity(args.model_path)
    protocol = dict(
        task="given_one_paper_text_evidence_retrieval",
        dataset_sha256=summary["dataset_sha256"],
        bundle_summary_sha256=sha256_file(args.bundle / "summary.json"),
        fixed_reference_files_sha256=cache_digest,
        implementation_sha256=sha256_file(Path(__file__)),
        distributed_implementation_sha256=sha256_file(Path(__file__).with_name("distributed_study.py")),
        model=model_info,
        query_ids_sha256=fingerprint([q["query_id"] for q in query_order]),
        total_queries=len(queries),
        selected_queries=len(query_order),
        partial_debug_only=bool(args.sample_questions),
        candidates="same BM25 + MiniLM RRF top 50 for every method",
        methods=METHODS,
        top_k=8,
        context_budget=summary["policy"]["context_budget"],
        tokenizer=tokenizer.identity,
        ce_max_length=args.max_length,
        ce_score="raw_single_logit_identity_activation",
        batch_size=args.batch_size,
        device=args.device,
        workers=world,
        mmr_lambda=MMR_LAMBDA,
        versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "sentence-transformers")
        },
        limitations=[
            "英文单篇论文开发集；不是跨论文、中文或多模态检索评估。",
            "已观察过开发集，不可视为最终未触碰测试集。",
            "标注可能不完整；证据覆盖不是最终答案正确率。",
            "上下文预算使用 MiniLM tokenizer，不代表生成模型的实际 token 数。",
        ],
    )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "protocol.json").write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    barrier()
    model = CrossEncoder(
        str(args.model_path),
        device=f"cuda:{local}" if world > 1 else args.device,
        max_length=args.max_length,
        trust_remote_code=False,
        local_files_only=True,
        model_kwargs={"use_safetensors": True},
    )
    rows, started, truncated, pair_count, inference_seconds = [], time.perf_counter(), 0, 0, 0.0
    policy = summary["policy"]
    local_queries = partition(query_order, rank, world)
    with (args.output / f"per-query.rank-{rank}.jsonl").open("x", encoding="utf-8") as stream:
        for index, query in enumerate(local_queries, 1):
            qid, pid = query["query_id"], query["paper_id"]
            ids = candidate_ids[qid]
            chunks = [corpus[cid] for cid in ids]
            pairs = [(query["question"], c["title"] + "\n" + c["text"]) for c in chunks]
            for question, passage in pairs:
                length = len(model.tokenizer(question, passage, truncation=False)["input_ids"])
                truncated += int(length > args.max_length)
            pair_count += len(pairs)
            start = time.perf_counter()
            with torch.inference_mode():
                scores = (
                    model.predict(
                        pairs,
                        batch_size=args.batch_size,
                        show_progress_bar=False,
                        activation_fn=torch.nn.Identity(),
                    )
                    if pairs
                    else []
                )
            inference_seconds += time.perf_counter() - start
            ranking = score_ranking(ids, list(scores))
            ranked_chunks = [corpus[row["chunk_id"]] for row in ranking]
            rrf_selected, _, rrf_used = budget_select(chunks[:8], policy["context_budget"], tokenizer.count)
            selections = {
                "rrf_top8": dict(
                    selected_ids=[c["id"] for c in rrf_selected], context_budget_units_used=rrf_used
                ),
                "ce_top8": select_evidence(
                    chunks, ranking, "ce_top8", policy["context_budget"], 8, tokenizer.count
                ),
                "ce_fill": fill_ranked(ranked_chunks, policy["context_budget"], 8, tokenizer.count),
                "lexical_mmr": select_evidence(
                    chunks, ranking, "lexical_mmr", policy["context_budget"], 8, tokenizer.count
                ),
                "paragraph_bundle": select_evidence(
                    chunks, ranking, "paragraph_bundle", policy["context_budget"], 8, tokenizer.count
                ),
            }
            # Gold evidence is consulted only after every rank and selection has been fixed.
            refs = query["reference_sets"]
            highlights, _ = highlight_references(qas[qid], refs, paragraphs[pid])
            row = dict(
                query_id=qid,
                paper_id=pid,
                candidate_ids_sha256=fingerprint(ids),
                candidate_count=len(ids),
                ce_ranking=ranking,
                paragraph_eligible=query["eligible_for_primary_summary"],
                highlight_eligible=query["eligible_for_primary_summary"] and bool(highlights),
                methods={},
            )
            for name, selection in selections.items():
                selected_ids = selection["selected_ids"]
                if len(selected_ids) != len(set(selected_ids)) or not set(selected_ids) <= set(ids):
                    raise ValueError("选择结果不属于同一批固定候选")
                selected = [corpus[cid] for cid in selected_ids]
                row["methods"][name] = dict(
                    selected_ids=selected_ids,
                    context_budget_units_used=selection["context_budget_units_used"],
                    paragraph=coverage(refs, selected, paragraphs[pid]),
                    highlight=highlight_coverage(highlights, selected, paragraphs[pid]),
                )
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            if rank == 0 and (index % 25 == 0 or index == len(local_queries)):
                print(f"GPU 0 evaluated {index}/{len(local_queries)} assigned questions", flush=True)
    (args.output / f"worker-{rank}.json").write_text(
        json.dumps(
            dict(
                rank=rank,
                questions=len(rows),
                pairs=pair_count,
                pairs_truncated=truncated,
                inference_seconds=inference_seconds,
                total_seconds=time.perf_counter() - started,
            )
        ),
        encoding="utf-8",
    )
    barrier()
    if rank != 0:
        barrier()
        shutdown()
        return None
    workers = [read_json(args.output / f"worker-{index}.json") for index in range(world)]
    rows = [
        json.loads(line)
        for index in range(world)
        for line in (args.output / f"per-query.rank-{index}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda row: row["query_id"])
    if [row["query_id"] for row in rows] != [row["query_id"] for row in query_order]:
        raise ValueError("多 GPU 汇总的问题不完整或重复")
    with (args.output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    result = dict(
        protocol_sha256=fingerprint(protocol),
        questions=len(rows),
        paragraph=aggregate(rows, "paragraph", "paragraph_eligible"),
        highlight=aggregate(rows, "highlight", "highlight_eligible"),
        paired_paragraph={
            f"{before}_to_{after}": paired(rows, before, after, "paragraph", "paragraph_eligible")
            for before, after in (
                ("rrf_top8", "ce_top8"),
                ("ce_top8", "ce_fill"),
                ("ce_fill", "lexical_mmr"),
                ("ce_fill", "paragraph_bundle"),
            )
        },
        pairs=sum(worker["pairs"] for worker in workers),
        pairs_truncated=sum(worker["pairs_truncated"] for worker in workers),
        per_query_sha256=sha256_file(args.output / "per-query.jsonl"),
        inference_seconds=sum(worker["inference_seconds"] for worker in workers),
        inference_seconds_note="sum across workers, not wall-clock latency",
        workers=workers,
        total_seconds=max(worker["total_seconds"] for worker in workers),
        total_seconds_note="maximum worker runtime after model loading, not end-to-end job time",
    )
    (args.output / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    barrier()
    shutdown()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="QASPER 固定混合候选的重排与证据集合开发对照（不训练）")
    for name in ("bundle", "dataset-dir", "reference", "tokenizer-json", "model-path", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--sample-questions", type=int, default=0, help="仅调试使用；0 表示完整 dev")
    args = parser.parse_args()
    report = run(args)
    if report is None:
        return
    print(
        json.dumps(
            {k: report[k] for k in ("questions", "paragraph", "highlight", "pairs", "pairs_truncated")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
