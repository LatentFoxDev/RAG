"""Frozen two-arm QASPER retrieval and shared GPU reranking, no provider calls."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from research_agent.learning.qasper_context_vector_fusion import blend_scores
from research_agent.learning.qasper_diagnose import LocalTokenizer, budget_select, digest, paper_chunks
from research_agent.learning.qasper_late_chunking import Encoder, prepare_paper
from research_agent.learning.qasper_rerank import checkpoint_identity, fingerprint, publish_new, read_json

ARMS = ("independent", "fusion")


def retrieval_pools(ids, scores_a, scores_b, cross, alpha):
    scores_fused = blend_scores(scores_a, scores_b, cross, alpha)
    if len(ids) != len(set(ids)) or len(ids) != len(scores_a):
        raise ValueError("片段 ID 或分数不一致")
    return {
        name: [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:50]]
        for name, scores in (("independent", scores_a), ("fusion", scores_fused))
    }


def run(
    dataset_dir,
    sample_dir,
    base_experiment,
    train_selection,
    reference_rerank,
    encoder_path,
    reranker_path,
    tokenizer_path,
    output,
):
    import torch
    from sentence_transformers import CrossEncoder

    if not torch.cuda.is_available():
        raise RuntimeError("GPU 未就绪，拒绝静默切换 CPU")
    sample = read_json(sample_dir / "sample.json")
    if sample["split"] not in {"train", "test"}:
        raise ValueError("样本划分无效")
    raw = (dataset_dir / f"qasper-{sample['split']}-v0.3.json").read_bytes()
    if digest(raw) != sample["dataset_sha256"]:
        raise ValueError("样本与原始数据身份不一致")
    data = json.loads(raw)
    base = read_json(base_experiment / "protocol.json")
    base_report = read_json(base_experiment / "summary.json")
    train = read_json(train_selection / "summary.json")
    train_config = read_json(train_selection / "protocol.json")
    if (
        base_report["protocol_sha256"] != fingerprint(base)
        or train["protocol_sha256"] != fingerprint(train_config)
        or train_config["pilot"] is not None
        or train_config["paper_count"] != 80
        or train_config["source_protocol_sha256"] != fingerprint(base)
        or train["selected_weight"] != 0.5
        or base["implementation_sha256"]
        != digest(Path(__file__).with_name("qasper_late_chunking.py").read_bytes())
    ):
        raise ValueError("模型或训练选参协议不匹配")
    for name, sha in base["model_sha256"].items():
        if digest((encoder_path / name).read_bytes()) != sha:
            raise ValueError("召回模型文件不匹配")
    if sample["split"] == "test" and set(x["paper_id"] for x in sample["papers"]) & set(
        sample["previously_used_test_papers"]
    ):
        raise ValueError("包含以前使用过的测试论文")
    if (
        len(sample["papers"]) != sample["count"]
        or len({x["paper_id"] for x in sample["papers"]}) != sample["count"]
    ):
        raise ValueError("样本论文不完整或重复")
    checkpoint = checkpoint_identity(reranker_path)
    if checkpoint["max_length"] != 512:
        raise ValueError("重排器长度不匹配")
    tokenizer = LocalTokenizer(tokenizer_path, 128)
    reference = read_json(reference_rerank / "protocol.json")
    reference_summary = read_json(reference_rerank / "summary.json")
    if (
        reference_summary["protocol_sha256"] != fingerprint(reference)
        or tokenizer.identity != reference["tokenizer"]
        or checkpoint["files_sha256"] != reference["checkpoint"]["files_sha256"]
    ):
        raise ValueError("预算 tokenizer 与基线不同")
    checkpoint["device"], checkpoint["batch_size"] = "cuda", 16
    config = dict(
        sample_sha256=digest((sample_dir / "sample.json").read_bytes()),
        source_protocol_sha256=fingerprint(base),
        training_summary_sha256=digest((train_selection / "summary.json").read_bytes()),
        reference_rerank_sha256=digest((reference_rerank / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        checkpoint=checkpoint,
        alpha=0.5,
        retrieval_top_k=50,
        rerank_top_k=8,
        budget=2048,
        budget_unit="local_minilm_tokenizer_not_provider",
        reranker_batch=16,
        candidate_scoring="union_scored_once_then_sorted_within_each_frozen_pool",
        device="cuda",
    )
    identity = fingerprint(config)
    if output.exists():
        if read_json(output / "protocol.json") != config:
            raise ValueError("续跑协议不匹配")
    else:
        output.mkdir(parents=True, exist_ok=False)
        publish_new(output / "protocol.json", config)
        (output / "questions").mkdir()
    encoder = Encoder(encoder_path, base["window"], base["batch"])
    reranker = CrossEncoder(
        str(reranker_path.resolve()),
        num_labels=1,
        device="cuda",
        max_length=512,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    if not isinstance(reranker.activation_fn, torch.nn.Identity):
        raise ValueError("重排器激活函数不匹配")
    started = time.perf_counter()
    for i, item in enumerate(sample["papers"], 1):
        pid, qid = item["paper_id"], item["query_id"]
        path = output / "questions" / f"{digest(qid.encode())}.json"
        if path.exists():
            if read_json(path)["protocol_sha256"] != identity:
                raise ValueError("缓存问题与协议不一致")
            continue
        paper = data[pid]
        matches = [q for q in paper["qas"] if q["question_id"] == qid]
        if len(matches) != 1:
            raise ValueError("问题不属于指定论文")
        question = matches[0]["question"]
        chunks, _ = paper_chunks(pid, paper, 900, 120)
        text, mapped = prepare_paper(pid, paper, chunks)
        av, bv = encoder.documents(text, mapped)
        qvector = encoder.questions([dict(query_id=qid, question=question)])[qid]
        ids = [c["id"] for c in chunks]
        index = {c["id"]: c for c in chunks}
        a, b = (torch.stack([v[c] for c in ids]) for v in (av, bv))
        pools = retrieval_pools(
            ids, (a @ qvector).tolist(), (b @ qvector).tolist(), (a * b).sum(dim=1).tolist(), 0.5
        )
        union = sorted({cid for pool in pools.values() for cid in pool})
        pairs = [(question, index[cid]["title"] + "\n" + index[cid]["text"]) for cid in union]
        lens = [
            len(x)
            for x in reranker.tokenizer(
                [x[0] for x in pairs],
                [x[1] for x in pairs],
                truncation=False,
                add_special_tokens=True,
                verbose=False,
            )["input_ids"]
        ]
        if any(n > 512 for n in lens):
            raise ValueError("重排候选超过 512 token，不能静默截断")
        values = reranker.predict(
            pairs, batch_size=16, show_progress_bar=False, convert_to_numpy=True
        ).tolist()
        if len(values) != len(union) or any(not math.isfinite(float(v)) for v in values):
            raise ValueError("重排输出无效")
        scores = {cid: float(v) for cid, v in zip(union, values, strict=True)}
        arms = {}
        for name in ARMS:
            ranks = sorted(pools[name], key=lambda cid: (-scores[cid], cid))
            selected, skipped, used = budget_select([index[cid] for cid in ranks[:8]], 2048, tokenizer.count)
            arms[name] = dict(
                candidate_ids=pools[name],
                rerank_top8=ranks[:8],
                selected=[
                    {
                        k: c[k]
                        for k in (
                            "id",
                            "document_id",
                            "paragraph_id",
                            "title",
                            "text",
                            "locator",
                            "start",
                            "end",
                        )
                    }
                    for c in selected
                ],
                skipped_ids=skipped,
                context_units=used,
            )
        publish_new(
            path,
            dict(
                query_id=qid,
                paper_id=pid,
                question=question,
                protocol_sha256=identity,
                pair_count=len(pairs),
                max_pair_tokens=max(lens, default=0),
                scores=scores,
                arms=arms,
            ),
        )
        print(f"候选与重排 {i}/{sample['count']}", flush=True)
    records = [
        read_json(output / "questions" / f"{digest(x['query_id'].encode())}.json") for x in sample["papers"]
    ]
    publish_new(output / "prepared.json", records)
    result = dict(
        protocol_sha256=identity,
        questions=len(records),
        prepared_sha256=digest((output / "prepared.json").read_bytes()),
        total_pair_count=sum(r["pair_count"] for r in records),
        max_pair_tokens=max(r["max_pair_tokens"] for r in records),
        seconds=time.perf_counter() - started,
        gpu_peak_mib=torch.cuda.max_memory_allocated() / 1024**2,
        limitations=[
            "已冻结模型和预算；输入为英文结构化论文，尚未评估最终回答。",
            "上下文预算单位是本地 tokenizer，不是生成模型 token。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="固定样本的双方案 GPU 检索与共同重排")
    for name in (
        "dataset-dir",
        "sample-dir",
        "base-experiment",
        "train-selection",
        "reference-rerank",
        "encoder-path",
        "reranker-path",
        "tokenizer-path",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = run(
        args.dataset_dir,
        args.sample_dir,
        args.base_experiment,
        args.train_selection,
        args.reference_rerank,
        args.encoder_path,
        args.reranker_path,
        args.tokenizer_path,
        args.output,
    )
    print(
        {
            k: result[k]
            for k in ("questions", "total_pair_count", "max_pair_tokens", "seconds", "gpu_peak_mib")
        }
    )


if __name__ == "__main__":
    main()
