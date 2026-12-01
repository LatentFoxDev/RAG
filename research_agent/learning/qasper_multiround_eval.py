"""Exploratory paired QASPER multi-round retrieval evaluation (dev only).

One paper/question per sample, selected before any retrieval or model call.
Uses the serving BM25 + MiniLM ranking and the production multi-round controller;
QASPER structured text has no PDF page images. It never touches the user's DB.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import random
import shutil
import statistics
import time
from pathlib import Path

from research_agent.config import ROOT, Settings
from research_agent.learning.qasper_diagnose import coverage, digest, paper_chunks, reference_sets
from research_agent.llm import ModelClient
from research_agent.local_embeddings import WEIGHT_SHA256, load_model
from research_agent.multi_round_retrieval import (
    CONTROLLER_OUTPUT_TOKENS,
    CONTROLLER_TIME_BUDGET_SECONDS,
    MAX_FOLLOWUPS,
    MAX_MODEL_ATTEMPTS,
    multi_round_search,
)
from research_agent.retrieval import LexicalSnapshot, candidate_pool, rank_pool
from research_agent.unified_retrieval import fuse_results

SEED = 20261101


def choose_sample(papers: dict, count: int, excluded_papers: set[str] | None = None) -> list[dict]:
    if type(count) is not int or not 1 <= count <= 30:
        raise ValueError("样本数量必须为 1 至 30。")
    rng = random.Random(SEED)
    ids = sorted(set(papers) - (excluded_papers or set()))
    rng.shuffle(ids)
    chosen = []
    for paper_id in ids:
        paper = papers[paper_id]
        chunks, paragraphs = paper_chunks(paper_id, paper, 900, 120)
        eligible = []
        for qa in paper["qas"]:
            refs, _, disagreement = reference_sets(qa, paragraphs)
            if (
                qa["question"].strip()
                and refs
                and not disagreement
                and all(len(ref["paragraph_alternatives"]) >= 2 for ref in refs)
            ):
                eligible.append(qa["question_id"])
        if eligible and chunks:
            chosen.append({"paper_id": paper_id, "question_id": rng.choice(sorted(eligible))})
        if len(chosen) == count:
            return chosen
    raise ValueError("满足固定规则的论文数量不足。")


def score_selection(results, chunks_by_id, references, paragraphs):
    selected = [chunks_by_id[item["chunk_id"]] for item in results if item.get("chunk_id") in chunks_by_id]
    scored = coverage(references, selected, paragraphs)
    evidence_ids = {pid for ref in references for group in ref["paragraph_alternatives"] for pid in group}
    return {
        "complete_annotated_set": scored["complete_any"],
        "best_reference_fraction": scored["best_reference_fraction"],
        "any_annotated_paragraph_hit": any(item["paragraph_id"] in evidence_ids for item in selected),
        "selected_chunks": [item["id"] for item in selected],
    }


async def run(
    dataset: Path,
    output: Path,
    model_dir: Path,
    count: int,
    workers: int,
    exclude_protocol: Path | None = None,
):
    if not 1 <= workers <= 3:
        raise ValueError("并发数量须为 1 至 3。")
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    raw = (dataset / "qasper-dev-v0.3.json").read_bytes()
    if digest(raw) != manifest["splits"]["dev"]["sha256"]:
        raise ValueError("QASPER 验证集身份与清单不一致。")
    papers = json.loads(raw)
    excluded = set()
    if exclude_protocol is not None:
        previous = json.loads(exclude_protocol.read_text(encoding="utf-8"))
        if previous.get("split") != "QASPER v0.3 dev" or previous.get("dataset_sha256") != digest(raw):
            raise ValueError("排除协议不是相同的 QASPER 验证集。")
        excluded = {item["paper_id"] for item in previous["papers"]}
        if not excluded <= set(papers):
            raise ValueError("排除协议包含未知论文。")
    chosen = choose_sample(papers, count, excluded)
    settings = Settings()
    if not settings.model_configured:
        raise ValueError("需要配置主模型才能进行真实多轮对照。")
    if hashlib.sha256((model_dir / "model.safetensors").read_bytes()).hexdigest() != WEIGHT_SHA256:
        raise ValueError("文字向量模型权重与固定版本不一致。")
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "split": "QASPER v0.3 dev",
        "scope": "paper-scoped, structured text only; not PDF visual retrieval",
        "selection": "one random eligible question per paper, all mappable reference sets have >=2 paragraphs",
        "seed": SEED,
        "papers": chosen,
        "excluded_paper_ids": sorted(excluded),
        "exclude_protocol_sha256": digest(exclude_protocol.read_bytes()) if exclude_protocol else None,
        "dataset_sha256": digest(raw),
        "encoder_weights_sha256": WEIGHT_SHA256,
        "controller_sha256": digest((ROOT / "research_agent/multi_round_retrieval.py").read_bytes()),
        "retrieval_sha256": digest((ROOT / "research_agent/retrieval.py").read_bytes()),
        "evaluation_sha256": digest(Path(__file__).read_bytes()),
        "model_name": settings.model_name,
        "model_thinking_config": settings.model_deepseek_thinking,
        "controller_config": {
            "deepseek_reasoning_effort": "low unless thinking explicitly disabled; other providers unchanged",
            "max_output_tokens_per_call": min(settings.model_max_tokens, CONTROLLER_OUTPUT_TOKENS),
            "max_model_attempts": MAX_MODEL_ATTEMPTS,
            "max_followups": MAX_FOLLOWUPS,
            "controller_time_budget_seconds": CONTROLLER_TIME_BUDGET_SECONDS,
            "original_plus_best_followup_rrf_k": 60,
        },
        "ranker": "none; same BM25 + normalized local MiniLM candidates as serving text retriever",
        "conditions": "same original question, chunks, encoder and top-8 budget; multi-round adds model calls",
        "label_policy": "references used only for preselection and after retrieval; no gold is passed to controller",
        "interpretation": "exploratory dev sample previously used in this project; not an untouched test or QA accuracy",
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    snapshot_dir = output / "source_snapshot"
    snapshot_dir.mkdir()
    for path in (
        ROOT / "research_agent/multi_round_retrieval.py",
        ROOT / "research_agent/retrieval.py",
        ROOT / "research_agent/unified_retrieval.py",
        ROOT / "research_agent/llm.py",
        Path(__file__),
    ):
        shutil.copyfile(path, snapshot_dir / path.name)
    print(f"固定样本 {count} 篇论文；正在加载本地 CPU 向量模型。", flush=True)
    encoder = await asyncio.to_thread(load_model, model_dir, 4)
    encoding_lock = asyncio.Lock()
    concurrency = asyncio.Semaphore(workers)
    model = ModelClient(settings)
    results = []

    async def encode(texts):
        async with encoding_lock:
            return await asyncio.to_thread(
                encoder.encode,
                texts,
                batch_size=16,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

    async def evaluate(sample):
        async with concurrency:
            started = time.perf_counter()
            paper = papers[sample["paper_id"]]
            qa = next(item for item in paper["qas"] if item["question_id"] == sample["question_id"])
            chunks, paragraphs = paper_chunks(sample["paper_id"], paper, 900, 120)
            references, _, disagreement = reference_sets(qa, paragraphs)
            if disagreement or not references:
                raise ValueError("样本资格发生变化。")
            source_chunks = {chunk["id"]: chunk for chunk in chunks}
            snapshot = LexicalSnapshot(chunks)
            corpus = await encode([chunk["title"] + "\n" + chunk["text"] for chunk in chunks])
            rankings = []
            retrieval_ms = []

            async def retrieve(query):
                begin = time.perf_counter()
                query_vector = (await encode([query]))[0]
                scores = [max(-1.0, min(1.0, float(value))) for value in corpus @ query_vector]
                pool = candidate_pool(query, chunks, scores, candidate_limit=100, snapshot=snapshot)
                ranked = rank_pool(pool, 100, "rrf")
                result = fuse_results(ranked, [], [], [], limit=100)
                rankings.append(result)
                retrieval_ms.append(round((time.perf_counter() - begin) * 1000))
                return result

            first = await retrieve(qa["question"])
            outcome = await multi_round_search(qa["question"], first, retrieve, model, limit=8)
            baseline = score_selection(first[:8], source_chunks, references, paragraphs)
            final = score_selection(outcome["results"], source_chunks, references, paragraphs)
            union = {}
            for ranking in rankings:
                union.update({item["id"]: item for item in ranking})
            row = {
                **sample,
                "question": qa["question"],
                "chunks": len(chunks),
                "references": len(references),
                "reference_sizes": [len(ref["paragraph_alternatives"]) for ref in references],
                "baseline": baseline,
                "multi_round": final,
                "baseline_candidates": score_selection(first, source_chunks, references, paragraphs),
                "union_candidates": score_selection(
                    list(union.values()), source_chunks, references, paragraphs
                ),
                "trace": outcome["trace"],
                "retrieval_ms": retrieval_ms,
                "elapsed_seconds_with_initial_encoding": round(time.perf_counter() - started, 2),
            }
            results.append(row)
            # Preserve completed observations if a later API call or process fails.
            with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
            print(f"完成 {len(results)}/{count}，停止原因 {row['trace']['stop_reason']}。", flush=True)
            return row

    rows = await asyncio.gather(*(evaluate(sample) for sample in chosen))
    index = {(item["paper_id"], item["question_id"]): index for index, item in enumerate(chosen)}
    rows.sort(key=lambda row: index[(row["paper_id"], row["question_id"])])
    (output / "per-question.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows), encoding="utf-8"
    )
    wins = sum(
        r["multi_round"]["complete_annotated_set"] and not r["baseline"]["complete_annotated_set"]
        for r in rows
    )
    losses = sum(
        r["baseline"]["complete_annotated_set"] and not r["multi_round"]["complete_annotated_set"]
        for r in rows
    )
    summary = {
        "sample_count": len(rows),
        "baseline_complete": sum(row["baseline"]["complete_annotated_set"] for row in rows),
        "multi_round_complete": sum(row["multi_round"]["complete_annotated_set"] for row in rows),
        "wins": wins,
        "losses": losses,
        "ties": len(rows) - wins - losses,
        "baseline_mean_fraction": statistics.mean(row["baseline"]["best_reference_fraction"] for row in rows),
        "multi_round_mean_fraction": statistics.mean(
            row["multi_round"]["best_reference_fraction"] for row in rows
        ),
        "baseline_candidates_complete": sum(
            row["baseline_candidates"]["complete_annotated_set"] for row in rows
        ),
        "union_candidates_complete": sum(row["union_candidates"]["complete_annotated_set"] for row in rows),
        "followup_questions": sum(len(row["trace"]["rounds"]) > 1 for row in rows),
        "model_attempts": sum(row["trace"]["model_attempts"] for row in rows),
        "known_model_tokens": sum(row["trace"]["model_tokens"] or 0 for row in rows),
        "unknown_token_questions": sum(row["trace"]["model_tokens"] is None for row in rows),
        "stop_reasons": {
            reason: sum(row["trace"]["stop_reason"] == reason for row in rows)
            for reason in sorted({row["trace"]["stop_reason"] for row in rows})
        },
        "elapsed_seconds_median": statistics.median(
            row["elapsed_seconds_with_initial_encoding"] for row in rows
        ),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--exclude-protocol", type=Path)
    args = parser.parse_args()
    asyncio.run(
        run(args.dataset, args.output, args.model_dir, args.count, args.workers, args.exclude_protocol)
    )


if __name__ == "__main__":
    main()
