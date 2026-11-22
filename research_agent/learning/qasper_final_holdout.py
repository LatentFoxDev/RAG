"""After model selection, evaluate a previously frozen QASPER test-paper subset.

This module does not train or choose a checkpoint. Its manifest must be frozen
before training and exclude all paper IDs found in the recorded prior-use audit.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from research_agent.learning.distributed_study import barrier, partition, setup_cuda, shutdown
from research_agent.learning.epoch_validation import predict_raw
from research_agent.learning.qasper_diagnose import (
    LocalTokenizer,
    budget_select,
    coverage,
    paper_chunks,
    reference_sets,
)
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_hybrid_ce_study import (
    fill_ranked,
    model_identity,
    score_ranking,
    sha256_file,
)
from research_agent.learning.qasper_late_chunking import rrf
from research_agent.learning.qasper_rerank import fingerprint, paired_summary, read_json
from research_agent.learning.qasper_select import select_evidence
from research_agent.local_embeddings import WEIGHT_SHA256
from research_agent.retrieval import LexicalSnapshot, candidate_pool, rank_pool

METHODS = ("rrf", "pretrained", "selected", "selected_fill", "selected_mmr", "selected_bundle")


def frozen_test_manifest(dataset_dir: Path, audit_path: Path, output: Path) -> dict:
    """Freeze paper IDs only; do not score, evaluate, or select by test outcomes."""
    source = dataset_dir / "qasper-test-v0.3.json"
    dataset_manifest = read_json(dataset_dir / "manifest.json")
    source_hash = sha256_file(source)
    if source_hash != dataset_manifest["splits"]["test"]["sha256"]:
        raise ValueError("QASPER 测试数据指纹不匹配")
    paper_ids = set(read_json(source))
    audit = read_json(audit_path)
    excluded, candidates = set(audit["excluded_papers"]), set(audit["candidate_papers"])
    if not excluded <= paper_ids or candidates != paper_ids - excluded or len(candidates) < 20:
        raise ValueError("测试论文审计结果与数据不一致，或剩余样本不足")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        kind="qasper_test_papers_fixed_before_training",
        split="test",
        dataset_sha256=source_hash,
        prior_use_audit_sha256=sha256_file(audit_path),
        excluded_papers=sorted(excluded),
        paper_ids=sorted(candidates),
        selection="all remaining paper IDs; no relevance, prediction, or test outcomes used for selection",
        caveats=[
            "已排除本地可审计的历史测试论文；字段扫描无法保证发现全部历史使用。",
            "无法保证预训练模型没有见过论文；不是 QASPER 官方完整测试集。",
            "仅评价给定单篇英文论文的文本证据定位，不代表中文、多模态或答案正确率。",
        ],
    )
    (output / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def verify_frozen_manifest(dataset_dir: Path, manifest_path: Path, audit_path: Path) -> dict:
    """Check identities before training without scoring or inspecting test answers."""
    manifest, audit = read_json(manifest_path), read_json(audit_path)
    source_hash = sha256_file(dataset_dir / "qasper-test-v0.3.json")
    dataset_manifest = read_json(dataset_dir / "manifest.json")
    ids = manifest["paper_ids"]
    if (
        manifest["kind"] != "qasper_test_papers_fixed_before_training"
        or manifest["dataset_sha256"] != source_hash
        or dataset_manifest["splits"]["test"]["sha256"] != source_hash
        or manifest["prior_use_audit_sha256"] != sha256_file(audit_path)
        or len(ids) != len(set(ids))
        or set(ids) != set(audit["candidate_papers"])
        or set(manifest["excluded_papers"]) != set(audit["excluded_papers"])
        or set(ids) & set(audit["excluded_papers"])
    ):
        raise ValueError("最终测试集身份或排除历史论文的规则发生变化")
    return manifest


def hybrid_ids(question: str, chunks: list, dense_ids: list, snapshot) -> list:
    pool = candidate_pool(question, chunks, candidate_limit=50, snapshot=snapshot)
    lexical = [row["id"] for row in rank_pool(pool, 50, "bm25")]
    if len(dense_ids) != len(set(dense_ids)) or not set(dense_ids) <= {c["id"] for c in chunks}:
        raise ValueError("向量检索结果包含重复或未知片段")
    return rrf(lexical, dense_ids, limit=50, constant=60)


def select_question(
    question, chunks, ids, pretrained, selected, counter, batch_size, *, include_rankings=False
):
    """Perform every prediction and selection without access to QA annotations."""
    corpus = {chunk["id"]: chunk for chunk in chunks}
    if len(ids) != len(set(ids)) or not set(ids) <= set(corpus):
        raise ValueError("固定候选不属于原论文")
    candidates = [corpus[cid] for cid in ids]
    pairs = [(question, c["title"] + "\n" + c["text"]) for c in candidates]
    base_scores = predict_raw(pretrained, pairs, batch_size)
    tuned_scores = base_scores if pretrained is selected else predict_raw(selected, pairs, batch_size)
    base_ranking = score_ranking(ids, base_scores)
    tuned_ranking = score_ranking(ids, tuned_scores)
    base_chunks = [corpus[row["chunk_id"]] for row in base_ranking]
    tuned_chunks = [corpus[row["chunk_id"]] for row in tuned_ranking]

    def top(chunks_in_order):
        chosen, _, used = budget_select(chunks_in_order[:8], 2048, counter)
        return dict(selected_ids=[chunk["id"] for chunk in chosen], context_budget_units_used=used)

    choices = {
        "rrf": top(candidates),
        "pretrained": top(base_chunks),
        "selected": top(tuned_chunks),
        "selected_fill": fill_ranked(tuned_chunks, 2048, 8, counter),
        "selected_mmr": select_evidence(candidates, tuned_ranking, "lexical_mmr", 2048, 8, counter),
        "selected_bundle": select_evidence(candidates, tuned_ranking, "paragraph_bundle", 2048, 8, counter),
    }
    return (choices, {"pretrained": base_ranking, "selected": tuned_ranking}) if include_rankings else choices


def summarize(rows: list) -> dict:
    eligible = [row for row in rows if row["eligible"]]
    metrics = {}
    for method in METHODS:
        values = [row["methods"][method] for row in eligible]
        metrics[method] = dict(
            complete_count=sum(value["paragraph"]["complete_any"] for value in values),
            complete_rate=sum(value["paragraph"]["complete_any"] for value in values) / len(values)
            if values
            else None,
            best_reference_fraction=sum(value["paragraph"]["best_reference_fraction"] for value in values)
            / len(values)
            if values
            else None,
        )
    return dict(eligible=len(eligible), methods=metrics)


def paired(rows: list, before: str, after: str) -> dict | None:
    adapted = []
    for row in rows:
        adapted.append(
            dict(
                paper_id=row["paper_id"],
                eligible_for_primary_summary=row["eligible"],
                bm25={"context": row["methods"][before]["paragraph"], **row["methods"][before]},
                cross_encoder={"context": row["methods"][after]["paragraph"], **row["methods"][after]},
            )
        )
    return paired_summary(adapted) if any(row["eligible_for_primary_summary"] for row in adapted) else None


def run(args) -> dict:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    rank, world, local = setup_cuda()
    if args.output.exists():
        raise ValueError("输出目录已存在，拒绝覆盖")
    barrier()
    manifest = verify_frozen_manifest(args.dataset_dir, args.manifest, args.audit)
    training = read_json(args.training_report)
    source_path = args.dataset_dir / "qasper-test-v0.3.json"
    raw_hash = sha256_file(source_path)
    source = read_json(source_path)
    ids = manifest["paper_ids"]
    if not set(ids) <= set(source):
        raise ValueError("最终测试集身份或排除历史论文的规则发生变化")
    if args.batch_size < 1 or args.embedding_batch_size < 1:
        raise ValueError("推理批量必须为正")
    selected_model = Path(training["selected_model"])
    if training["selected_for_use"] not in ("pretrained", "fine_tuned") or not selected_model.is_dir():
        raise ValueError("训练后模型选择报告无效")
    if (
        training["selected_for_use"] == "pretrained"
        and selected_model.resolve() != args.baseline_model.resolve()
    ):
        raise ValueError("报告中的原始模型路径不一致")
    if (
        training["selected_for_use"] == "fine_tuned"
        and selected_model.resolve() != Path(training["best_trained_model"]).resolve()
    ):
        raise ValueError("报告中的微调模型路径不一致")
    if sha256_file(args.embedding_model / "model.safetensors") != WEIGHT_SHA256:
        raise ValueError("最终测试使用的向量模型与既定基线不同")
    tokenizer = LocalTokenizer(args.tokenizer_json, 128)
    frozen_reference = read_json(args.reference / "protocol.json")
    for filename, expected in frozen_reference["model_sha256"].items():
        if Path(filename).name != filename or sha256_file(args.embedding_model / filename) != expected:
            raise ValueError("最终测试向量模型的文件与开发集基线不同")
    if tokenizer.identity["sha256"] != frozen_reference["model_sha256"]["tokenizer.json"]:
        raise ValueError("最终测试的预算 tokenizer 与开发集基线不同")
    protocol = dict(
        task="given_one_paper_text_evidence_retrieval",
        heldout_manifest_sha256=sha256_file(args.manifest),
        prior_audit_sha256=sha256_file(args.audit),
        training_report_sha256=sha256_file(args.training_report),
        implementation_sha256={
            path.name: sha256_file(path)
            for path in (
                Path(__file__),
                Path(__file__).with_name("distributed_study.py"),
                Path(__file__).with_name("epoch_validation.py"),
                Path(__file__).with_name("qasper_select.py"),
                Path(__file__).with_name("qasper_diagnose.py"),
                Path(__file__).with_name("qasper_highlights.py"),
                Path(__file__).resolve().parents[1] / "retrieval.py",
            )
        },
        dataset_sha256=raw_hash,
        papers=len(ids),
        embedding_model_weight_sha256=WEIGHT_SHA256,
        dev_reference_protocol_sha256=sha256_file(args.reference / "protocol.json"),
        embedding_max_length=128,
        tokenizer=tokenizer.identity,
        pretrained=model_identity(args.baseline_model),
        selected=model_identity(selected_model),
        selected_for_use=training["selected_for_use"],
        candidate="same per-paper BM25 + MiniLM RRF top-50 for every method",
        score="raw_single_logit_identity_activation",
        top_k=8,
        context_budget=2048,
        ce_max_length=512,
        batch_size=args.batch_size,
        workers=world,
        caveats=manifest["caveats"],
    )
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "protocol.json").write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    barrier()
    device = f"cuda:{local}" if world > 1 else "cuda"
    encoder = SentenceTransformer(
        str(args.embedding_model), device=device, local_files_only=True, trust_remote_code=False
    )
    if encoder.max_seq_length != 128:
        raise ValueError("向量模型截断长度与既定基线不一致")
    pretrained = CrossEncoder(
        str(args.baseline_model),
        device=device,
        max_length=512,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    selected = (
        pretrained
        if selected_model.resolve() == args.baseline_model.resolve()
        else CrossEncoder(
            str(selected_model),
            device=device,
            max_length=512,
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
    )
    rows, started = [], time.perf_counter()
    local_ids = partition(ids, rank, world)
    with (args.output / f"per-query.rank-{rank}.jsonl").open("x", encoding="utf-8") as stream:
        for index, paper_id in enumerate(local_ids, 1):
            paper = source[paper_id]
            chunks, paragraphs = paper_chunks(paper_id, paper, 900, 120)
            questions = paper["qas"]
            if chunks and questions:
                vectors = encoder.encode(
                    [c["title"] + "\n" + c["text"] for c in chunks],
                    batch_size=args.embedding_batch_size,
                    normalize_embeddings=True,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
                qvectors = encoder.encode(
                    [q["question"] for q in questions],
                    batch_size=args.embedding_batch_size,
                    normalize_embeddings=True,
                    convert_to_tensor=True,
                    show_progress_bar=False,
                )
                dense_scores = (qvectors @ vectors.T).cpu().numpy()
            snapshot = LexicalSnapshot(chunks)
            corpus = {chunk["id"]: chunk for chunk in chunks}
            for qindex, qa in enumerate(questions):
                dense_ids = (
                    [
                        chunks[i]["id"]
                        for i in sorted(
                            range(len(chunks)),
                            key=lambda i: (-float(dense_scores[qindex, i]), chunks[i]["id"]),
                        )[:50]
                    ]
                    if chunks
                    else []
                )
                candidates = hybrid_ids(qa["question"], chunks, dense_ids, snapshot)
                choices, rankings = select_question(
                    qa["question"],
                    chunks,
                    candidates,
                    pretrained,
                    selected,
                    tokenizer.count,
                    args.batch_size,
                    include_rankings=True,
                )
                # Only now are test evidence labels read, after every method has selected.
                refs, _, disagree = reference_sets(qa, paragraphs)
                highlights, _ = highlight_references(qa, refs, paragraphs)
                row = dict(
                    query_id=qa["question_id"],
                    paper_id=paper_id,
                    candidate_ids=candidates,
                    candidate_sha256=fingerprint(candidates),
                    rankings=rankings,
                    eligible=bool(refs) and not disagree,
                    highlight_eligible=bool(refs) and not disagree and bool(highlights),
                    methods={},
                )
                for method, choice in choices.items():
                    selected_chunks = [corpus[cid] for cid in choice["selected_ids"]]
                    row["methods"][method] = dict(
                        selected_ids=choice["selected_ids"],
                        context_budget_units_used=choice["context_budget_units_used"],
                        paragraph=coverage(refs, selected_chunks, paragraphs),
                        highlight=highlight_coverage(highlights, selected_chunks, paragraphs),
                    )
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
            if rank == 0 and (index % 25 == 0 or index == len(local_ids)):
                stream.flush()
                print(f"GPU 0 heldout papers {index}/{len(local_ids)}", flush=True)
    (args.output / f"worker-{rank}.json").write_text(
        json.dumps(
            dict(rank=rank, paper_ids=local_ids, questions=len(rows), seconds=time.perf_counter() - started)
        ),
        encoding="utf-8",
    )
    barrier()
    if rank != 0:
        barrier()
        shutdown()
        return None
    workers = [read_json(args.output / f"worker-{index}.json") for index in range(world)]
    assigned = [pid for worker in workers for pid in worker["paper_ids"]]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(ids):
        raise ValueError("多 GPU 测试论文汇总不完整或重复")
    rows = [
        json.loads(line)
        for index in range(world)
        for line in (args.output / f"per-query.rank-{index}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    rows.sort(key=lambda row: (row["paper_id"], row["query_id"]))
    expected = sorted((pid, qa["question_id"]) for pid in ids for qa in source[pid]["qas"])
    if len(expected) != len(set(expected)) or [(r["paper_id"], r["query_id"]) for r in rows] != expected:
        raise ValueError("多 GPU 测试问题汇总不完整或重复")
    with (args.output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary = dict(
        protocol_sha256=fingerprint(protocol),
        papers=len(ids),
        questions=len(rows),
        paragraph=summarize(rows),
        paired_paragraph={
            f"{a}_to_{b}": paired(rows, a, b)
            for a, b in (
                ("rrf", "pretrained"),
                ("pretrained", "selected"),
                ("selected_fill", "selected_mmr"),
                ("selected_fill", "selected_bundle"),
            )
        },
        per_query_sha256=sha256_file(args.output / "per-query.jsonl"),
        workers=workers,
        seconds=max(worker["seconds"] for worker in workers),
    )
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    barrier()
    shutdown()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="仅在选择模型后运行的 QASPER 保留论文文本检索评测")
    for name in (
        "dataset-dir",
        "manifest",
        "audit",
        "training-report",
        "baseline-model",
        "embedding-model",
        "tokenizer-json",
        "reference",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--embedding-batch-size", type=int, default=32)
    args = parser.parse_args()
    result = run(args)
    if result is None:
        return
    print(
        json.dumps(
            {"papers": result["papers"], "questions": result["questions"], "paragraph": result["paragraph"]},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
