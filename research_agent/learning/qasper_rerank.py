"""Frozen-candidate QASPER CrossEncoder comparison; local inference only.

No gold labels enter scoring, no provider settings/production DB are loaded, and
resumable scores are tied to the exact dataset, candidates, model and policy.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import math
import os
import random
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from research_agent.learning.qasper_diagnose import (
    LocalTokenizer,
    budget_select,
    coverage,
    digest,
    paper_chunks,
    reference_sets,
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode())


def load_bundle(bundle: Path, dataset_dir: Path):
    summary = read_json(bundle / "summary.json")
    if summary.get("split") not in {"train", "dev"}:
        raise ValueError("重排开发评测只允许 train/dev")
    policy = summary["policy"]
    if (
        policy.get("task") != "given_paper_text_evidence_retrieval"
        or policy.get("method") != "existing_bm25"
        or policy.get("packing") != "rank_order_skip_nonfitting_whole_chunks"
    ):
        raise ValueError("未知基线协议")
    for name in ("corpus.jsonl", "queries.jsonl"):
        if digest((bundle / name).read_bytes()) != summary["artifact_sha256"][name]:
            raise ValueError("固定语料或候选文件指纹不匹配")
    raw = (dataset_dir / f"qasper-{summary['split']}-v0.3.json").read_bytes()
    if digest(raw) != summary["dataset_sha256"]:
        raise ValueError("原始 QASPER 数据指纹不匹配")
    data = json.loads(raw)
    corpus_rows, queries = read_rows(bundle / "corpus.jsonl"), read_rows(bundle / "queries.jsonl")
    corpus = {c["id"]: c for c in corpus_rows}
    if len(corpus) != len(corpus_rows):
        raise ValueError("语料片段 ID 重复")
    known_queries, paragraphs = {}, {}
    expected_ids = set()
    for pid, paper in data.items():
        expected, paragraphs[pid] = paper_chunks(pid, paper, policy["chunk_size"], policy["overlap"])
        for chunk in expected:
            expected_ids.add(chunk["id"])
            stored = corpus.get(chunk["id"], {})
            if any(stored.get(key) != value for key, value in chunk.items()):
                raise ValueError("固定片段与原始资料不一致")
        for qa in paper["qas"]:
            if qa["question_id"] in known_queries:
                raise ValueError("原始问题 ID 重复")
            known_queries[qa["question_id"]] = (pid, qa)
    if expected_ids != set(corpus):
        raise ValueError("固定语料不完整或包含额外片段")
    seen = set()
    for row in queries:
        qid = row["query_id"]
        if qid in seen or qid not in known_queries:
            raise ValueError("固定问题重复或未知")
        seen.add(qid)
        pid, qa = known_queries[qid]
        if row["question"] != qa["question"] or row["paper_id"] != pid:
            raise ValueError("问题内容或论文归属不一致")
        refs, audit, disagreement = reference_sets(qa, paragraphs[pid])
        if (
            row["reference_sets"] != refs
            or row["annotation_audit"] != audit
            or row["eligible_for_primary_summary"] != (bool(refs) and not disagreement)
        ):
            raise ValueError("证据标签或评测资格与原数据不一致")
        pairs = [(c["chunk_id"], c["score"]) for c in row["candidates"]]
        ids = [cid for cid, _ in pairs]
        if (
            len(ids) != len(set(ids))
            or len(ids) > policy["candidate_limit"]
            or any(cid not in corpus or corpus[cid]["document_id"] != pid for cid in ids)
        ):
            raise ValueError("候选重复、超限或跨论文")
        if any(type(score) not in (int, float) or not math.isfinite(score) for _, score in pairs):
            raise ValueError("候选分数无效")
        if digest(json.dumps(pairs).encode()) != row["candidate_sha256"]:
            raise ValueError("逐题候选指纹不一致")
    if seen != set(known_queries) or len(queries) != summary["questions"]:
        raise ValueError("问题集合不完整，禁止静默只评测部分题")
    return summary, corpus, queries, paragraphs


def validate_ranking(ranked: list, inputs: list) -> list:
    expected = {c["id"]: c for c in inputs}
    if not isinstance(ranked, list) or len(ranked) != len(inputs):
        raise ValueError("重排必须保留全部固定候选")
    seen, scores = set(), []
    for row in ranked:
        cid, score = row.get("id"), row.get("score")
        if cid not in expected or cid in seen:
            raise ValueError("重排返回重复或额外候选")
        seen.add(cid)
        if type(score) not in (int, float) or not math.isfinite(score):
            raise ValueError("重排分数必须为有限数值")
        if any(row.get(k) != expected[cid][k] for k in ("document_id", "title", "text", "locator")):
            raise ValueError("重排改变了来源或原文")
        scores.append(dict(chunk_id=cid, score=float(score)))
    return sorted(scores, key=lambda c: (-c["score"], c["chunk_id"]))


def evaluate_ranking(row, ranking, corpus, paragraphs, policy, counter):
    top = [corpus[c["chunk_id"]] for c in ranking[: policy["top_k"]]]
    selected, skipped, used = budget_select(top, policy["context_budget"], counter)
    refs = row["reference_sets"]
    return dict(
        top_k=coverage(refs, top, paragraphs),
        context=coverage(refs, selected, paragraphs),
        selected_ids=[c["id"] for c in selected],
        budget_skipped_ids=skipped,
        context_budget_units_used=used,
    )


def paired_summary(results, *, seed=42, samples=2000):
    rows = [r for r in results if r["eligible_for_primary_summary"]]
    if not rows:
        raise ValueError("没有可评测问题")
    methods = {}
    for name in ("bm25", "cross_encoder"):
        methods[name] = dict(
            complete_context_count=sum(r[name]["context"]["complete_any"] for r in rows),
            complete_context_rate=sum(r[name]["context"]["complete_any"] for r in rows) / len(rows),
            best_reference_coverage=sum(r[name]["context"]["best_reference_fraction"] for r in rows)
            / len(rows),
            mean_context_units=sum(r[name]["context_budget_units_used"] for r in rows) / len(rows),
        )
    transitions = dict(improved=0, regressed=0, both_complete=0, both_incomplete=0)
    groups = defaultdict(list)
    for row in rows:
        before, after = (row[n]["context"]["complete_any"] for n in ("bm25", "cross_encoder"))
        key = (
            "both_complete"
            if before and after
            else "regressed"
            if before
            else "improved"
            if after
            else "both_incomplete"
        )
        transitions[key] += 1
        groups[row["paper_id"]].append(int(after) - int(before))
    means = [sum(values) / len(values) for _, values in sorted(groups.items())]
    rng = random.Random(seed)
    estimates = sorted(sum(rng.choices(means, k=len(means))) / len(means) for _ in range(samples))

    def quantile(p):
        index = (len(estimates) - 1) * p
        low, high = math.floor(index), math.ceil(index)
        return estimates[low] + (estimates[high] - estimates[low]) * (index - low)

    return dict(
        primary_questions=len(rows),
        methods=methods,
        transitions=transitions,
        paper_macro_paired_bootstrap=dict(
            papers=len(means),
            seed=seed,
            samples=samples,
            mean_difference=sum(means) / len(means),
            percentile_95_interval=[quantile(0.025), quantile(0.975)],
            estimand="equal_weight_per_paper_mean_of_within_paper_question_differences",
        ),
    )


def publish_new(path, value):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        os.link(temporary, path)  # Atomic, refuses replacement of a concurrent score.
    finally:
        temporary.unlink(missing_ok=True)


def run_comparison(bundle, dataset_dir, output, tokenizer, scorer, model_identity, *, resume=False):
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    policy = summary["policy"]
    if tokenizer.identity != policy["tokenizer"]:
        raise ValueError("预算 tokenizer 与冻结基线不同")
    # Verify the baseline before any expensive inference.
    baselines = {}
    for row in queries:
        baseline = evaluate_ranking(
            row, row["candidates"], corpus, paragraphs[row["paper_id"]], policy, tokenizer.count
        )
        if (
            baseline["context"] != row["stages"]["context"]
            or baseline["top_k"] != row["stages"]["top_k"]
            or baseline["selected_ids"] != row["selected_ids"]
            or baseline["context_budget_units_used"] != row["context_budget_units_used"]
        ):
            raise ValueError("无法精确复现冻结的 BM25 基线")
        baselines[row["query_id"]] = baseline
    config = dict(
        version=1,
        bundle_summary_sha256=digest((bundle / "summary.json").read_bytes()),
        dataset_sha256=summary["dataset_sha256"],
        artifact_sha256=summary["artifact_sha256"],
        policy=policy,
        model=model_identity,
        implementation_sha256={
            name: digest((Path(__file__).resolve().parents[1] / name).read_bytes())
            for name in ("learning/qasper_rerank.py", "learning/qasper_diagnose.py", "neural_ranker.py")
        },
    )
    if resume:
        if read_json(output / "run_config.json") != config:
            raise ValueError("续跑配置、代码或输入发生变化，必须使用新目录")
        if (output / "summary.json").exists():
            raise ValueError("实验已完成，拒绝覆盖结果")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "scores").mkdir()
        publish_new(output / "run_config.json", config)
    started, results, reused = time.perf_counter(), [], 0
    for index, row in enumerate(queries):
        qid = row["query_id"]
        path = output / "scores" / f"{digest(qid.encode())}.json"
        # Deliberately project away all evidence labels and oracle fields.
        inputs = [
            {k: corpus[c["chunk_id"]][k] for k in ("id", "document_id", "title", "text", "locator")}
            for c in row["candidates"]
        ]
        identity = fingerprint(dict(question=row["question"], inputs=inputs, config=config))
        if path.exists():
            saved = read_json(path)
            if saved.get("input_sha256") != identity or saved.get("query_id") != qid:
                raise ValueError("已保存分数与当前输入不一致")
            reused += 1
        else:
            inference_start = time.perf_counter()
            ranked = scorer(row["question"], [dict(c) for c in inputs]) if inputs else []
            saved = dict(
                query_id=qid,
                input_sha256=identity,
                ranking=validate_ranking(ranked, inputs),
                seconds=time.perf_counter() - inference_start,
            )
            publish_new(path, saved)
        scores = saved["ranking"]
        # Revalidate cached scores too; IDs and order cannot silently change.
        validated = validate_ranking([{**corpus[c["chunk_id"]], "score": c["score"]} for c in scores], inputs)
        if (
            validated != scores
            or type(saved["seconds"]) not in (int, float)
            or not math.isfinite(saved["seconds"])
            or saved["seconds"] < 0
        ):
            raise ValueError("缓存分数顺序或耗时无效")
        results.append(
            dict(
                query_id=qid,
                paper_id=row["paper_id"],
                eligible_for_primary_summary=row["eligible_for_primary_summary"],
                candidate_sha256=row["candidate_sha256"],
                bm25=baselines[qid],
                cross_encoder=evaluate_ranking(
                    row, scores, corpus, paragraphs[row["paper_id"]], policy, tokenizer.count
                ),
                inference_seconds=saved["seconds"],
            )
        )
        if (index + 1) % 10 == 0 or index + 1 == len(queries):
            print(
                f"重排完成 {index + 1}/{len(queries)}，本轮耗时 {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    report = dict(
        created_at=datetime.now(UTC).isoformat(),
        questions=len(results),
        **paired_summary(results),
        reused_queries=reused,
        invocation_seconds=time.perf_counter() - started,
        recorded_inference_seconds=sum(r["inference_seconds"] for r in results),
        config_sha256=fingerprint(config),
        limitations=[
            "验证集开发对照，不是独立测试集或中文/跨论文泛化结论。",
            "指标是完整标注段落集合保留，不是回答正确率；未标注不视为负例。",
            "全题评分，主汇总资格与冻结基线一致；未调参或微调，未调用生成模型。",
            "bootstrap 按论文等权，和题目宏平均不是同一个统计量；只表示该抽样下的不确定性。",
            "预算使用冻结的本地 tokenizer，不是 DeepSeek token；重排耗时含首次模型加载。",
        ],
    )
    # Single final report keeps per-query output and statistics consistent.
    report["per_query"] = results
    publish_new(output / "summary.json", report)
    return report


def checkpoint_identity(path):
    from research_agent.neural_ranker import _checkpoint

    resolved, signature, max_length = _checkpoint(str(path))
    path = Path(resolved)
    manifest = read_json(path / "download_manifest.json")
    for name, expected in manifest["files_sha256"].items():
        if Path(name).name != name or digest((path / name).read_bytes()) != expected:
            raise ValueError("模型文件与下载指纹不一致")
    return dict(
        repo_id=manifest["repo_id"],
        revision=manifest["revision"],
        license=manifest["license"],
        files_sha256={name: digest((path / name).read_bytes()) for name, _, _ in signature},
        max_length=max_length,
        activation="checkpoint_default",
        batch_size=8,
        device="cpu",
        versions={
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "sentence-transformers", "tokenizers")
        },
    )


def main():
    parser = argparse.ArgumentParser(description="冻结候选的 QASPER 本地 CrossEncoder 对照")
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.threads <= 32:
        parser.error("threads 必须在 1 至 32 之间")
    import torch

    from research_agent.neural_ranker import rerank_local

    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    model = checkpoint_identity(args.model_path)
    model["threads"] = args.threads
    report = run_comparison(
        args.bundle,
        args.dataset_dir,
        args.output,
        LocalTokenizer(args.tokenizer_json, 128),
        lambda q, chunks: rerank_local(q, chunks, str(args.model_path), limit=len(chunks)),
        model,
        resume=args.resume,
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("primary_questions", "methods", "transitions", "paper_macro_paired_bootstrap")
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
