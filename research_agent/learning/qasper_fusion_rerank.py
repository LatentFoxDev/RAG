"""Post-hoc shared CrossEncoder test over frozen vector-fusion candidate sets."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from research_agent.learning.qasper_diagnose import LocalTokenizer, budget_select, coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import (
    checkpoint_identity,
    fingerprint,
    load_bundle,
    paired_summary,
    publish_new,
    read_json,
)

METHODS = ("bm25", "1.0", "0.5", "0.0", "rrf_1.0", "rrf_0.5", "rrf_0.0")


def rank_subsets(pools, scores):
    """Rerank each fixed pool by shared scores; never add a candidate to any pool."""
    union = {cid for ids in pools.values() for cid in ids}
    if set(scores) != union or any(len(ids) != len(set(ids)) for ids in pools.values()):
        raise ValueError("候选池或共享分数不完整")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in scores.values()):
        raise ValueError("重排分数必须是有限数值")
    return {name: sorted(ids, key=lambda cid: (-scores[cid], cid)) for name, ids in pools.items()}


def run(bundle, dataset_dir, fusion, fusion_audit, model_path, tokenizer_path, output, batch):
    import torch
    import transformers
    from sentence_transformers import CrossEncoder

    if not torch.cuda.is_available() or type(batch) is not int or batch < 1:
        raise ValueError("需要 CUDA 和正批量")
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    fconf, freport = read_json(fusion / "protocol.json"), read_json(fusion / "summary.json")
    audit = read_json(fusion_audit / "verification.json")
    if (
        summary["split"] != "dev"
        or fconf["split"] != "dev"
        or freport["protocol_sha256"] != fingerprint(fconf)
        or fconf["bundle_summary_sha256"] != digest((bundle / "summary.json").read_bytes())
        or fconf["selected_weight"] != 0.5
        or audit["status"] != "passed"
        or audit["dev"]["summary_sha256"] != digest((fusion / "summary.json").read_bytes())
    ):
        raise ValueError("向量融合实验及其核验身份不一致")
    checkpoint = checkpoint_identity(model_path)
    if checkpoint["max_length"] != 512:
        raise ValueError("CrossEncoder 最大输入长度与原实验不一致")
    checkpoint["device"], checkpoint["batch_size"] = "cuda", batch
    tokenizer = LocalTokenizer(tokenizer_path, 128)
    if tokenizer.identity != summary["policy"]["tokenizer"]:
        raise ValueError("上下文预算 tokenizer 与原实验不一致")
    raw = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {q["question_id"]: q for p in raw.values() for q in p["qas"]}
    config = dict(
        dataset_sha256=summary["dataset_sha256"],
        bundle_summary_sha256=digest((bundle / "summary.json").read_bytes()),
        fusion_summary_sha256=digest((fusion / "summary.json").read_bytes()),
        fusion_audit_sha256=digest((fusion_audit / "verification.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        checkpoint=checkpoint,
        tokenizer=tokenizer.identity,
        methods=list(METHODS),
        batch=batch,
        rerank="one_shared_crossencoder_score_per_query_candidate_restrict_each_pool",
        model_input="question_and_title_newline_chunk",
        max_length=512,
        context="top8_then_whole_chunk_skip_with_2048_local_tokenizer_units",
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        transformers_version=transformers.__version__,
    )
    identity = fingerprint(config)
    if output.exists():
        if read_json(output / "protocol.json") != config:
            raise ValueError("续跑协议或输入身份不一致")
    else:
        output.mkdir(parents=True, exist_ok=False)
        publish_new(output / "protocol.json", config)
        (output / "scores").mkdir()
    model = CrossEncoder(
        str(model_path.resolve()),
        num_labels=1,
        device="cuda",
        max_length=512,
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
    if not isinstance(model.activation_fn, torch.nn.Identity):
        raise ValueError("重排模型默认激活与原实验不一致")
    records, cached_papers = [], {}
    started = time.perf_counter()
    for index, q in enumerate(queries, 1):
        qid, pid = q["query_id"], q["paper_id"]
        if pid not in cached_papers:
            path = fusion / "papers" / f"{digest(pid.encode())}.json"
            if digest(path.read_bytes()) != audit["dev"]["paper_file_sha256"].get(path.name):
                raise ValueError("融合实验逐篇记录与核验指纹不一致")
            saved = read_json(path)
            if saved["paper_id"] != pid or saved["protocol_sha256"] != fingerprint(fconf):
                raise ValueError("融合逐篇记录身份不一致")
            cached_papers[pid] = {r["query_id"]: r for r in saved["queries"]}
        source = cached_papers[pid][qid]["rankings"]
        pools = {"bm25": [c["chunk_id"] for c in q["candidates"]], **{k: source[k] for k in METHODS[1:]}}
        if any(
            len(ids) > 50 or any(cid not in corpus or corpus[cid]["document_id"] != pid for cid in ids)
            for ids in pools.values()
        ):
            raise ValueError("候选超过 50 或跨论文")
        union = sorted({cid for ids in pools.values() for cid in ids})
        pairs = [(q["question"], corpus[cid]["title"] + "\n" + corpus[cid]["text"]) for cid in union]
        input_id = fingerprint(dict(query_id=qid, pairs=pairs, pools=pools, protocol=identity))
        score_path = output / "scores" / f"{digest(qid.encode())}.json"
        if score_path.exists():
            saved = read_json(score_path)
            if saved["input_sha256"] != input_id or saved["query_id"] != qid:
                raise ValueError("缓存重排分数身份不匹配")
            scores = saved["scores"]
        else:
            lengths = (
                [
                    len(x)
                    for x in model.tokenizer(
                        [a for a, _ in pairs],
                        [b for _, b in pairs],
                        truncation=False,
                        add_special_tokens=True,
                        verbose=False,
                    )["input_ids"]
                ]
                if pairs
                else []
            )
            predictions = (
                model.predict(
                    pairs, batch_size=batch, show_progress_bar=False, convert_to_numpy=True
                ).tolist()
                if pairs
                else []
            )
            if len(predictions) != len(union):
                raise ValueError("重排输出数量错误")
            scores = {cid: float(score) for cid, score in zip(union, predictions, strict=True)}
            rank_subsets(pools, scores)
            publish_new(
                score_path,
                dict(
                    query_id=qid,
                    input_sha256=input_id,
                    scores=scores,
                    pair_count=len(pairs),
                    truncated_pairs=sum(x > 512 for x in lengths),
                    max_pair_tokens=max(lengths, default=0),
                ),
            )
        ranked = rank_subsets(pools, scores)
        # Label access occurs only after every candidate pool and score is frozen.
        hrefs, _ = highlight_references(qas[qid], q["reference_sets"], paragraphs[pid])
        measures = {}
        for name, ids in ranked.items():
            top = [corpus[cid] for cid in ids[:8]]
            selected, _, used = budget_select(top, 2048, tokenizer.count)
            measures[name] = dict(
                top8=dict(
                    paragraph=coverage(q["reference_sets"], top, paragraphs[pid]),
                    highlight=highlight_coverage(hrefs, top, paragraphs[pid]),
                ),
                context=dict(
                    paragraph=coverage(q["reference_sets"], selected, paragraphs[pid]),
                    highlight=highlight_coverage(hrefs, selected, paragraphs[pid]),
                ),
                context_budget_units_used=used,
                selected_ids=[c["id"] for c in selected],
            )
        records.append(
            dict(
                query_id=qid,
                paper_id=pid,
                eligible=q["eligible_for_primary_summary"],
                highlight_eligible=q["eligible_for_primary_summary"] and bool(hrefs),
                candidates=pools,
                ranked={name: ids[:8] for name, ids in ranked.items()},
                metrics=measures,
            )
        )
        if index % 50 == 0 or index == len(queries):
            print(f"候选池共同重排 {index}/{len(queries)}", flush=True)
    comparisons = {}
    for kind in ("top8", "context"):
        for field, eligible in (("paragraph", "eligible"), ("highlight", "highlight_eligible")):
            for prefix in ("", "rrf_"):
                old, new = prefix + "1.0", prefix + "0.5"
                pairs = [
                    dict(
                        query_id=r["query_id"],
                        paper_id=r["paper_id"],
                        eligible_for_primary_summary=r[eligible],
                        bm25=dict(
                            context=r["metrics"][old][kind][field],
                            context_budget_units_used=r["metrics"][old]["context_budget_units_used"],
                        ),
                        cross_encoder=dict(
                            context=r["metrics"][new][kind][field],
                            context_budget_units_used=r["metrics"][new]["context_budget_units_used"],
                        ),
                    )
                    for r in records
                ]
                compared = paired_summary(pairs)
                compared["methods"] = {
                    old: compared["methods"]["bm25"],
                    new: compared["methods"]["cross_encoder"],
                }
                comparisons[f"{kind}_{field}_{prefix or 'dense'}"] = compared
    all_scores = [read_json(output / "scores" / f"{digest(q['query_id'].encode())}.json") for q in queries]
    counts = {
        name: {
            kind: {
                field: sum(r["metrics"][name][kind][field]["complete_any"] for r in records if r[eligibility])
                for field, eligibility in (("paragraph", "eligible"), ("highlight", "highlight_eligible"))
            }
            for kind in ("top8", "context")
        }
        for name in METHODS
    }
    publish_new(output / "per-query.json", records)
    result = dict(
        protocol_sha256=identity,
        questions=len(records),
        eligible=sum(r["eligible"] for r in records),
        highlight_eligible=sum(r["highlight_eligible"] for r in records),
        counts=counts,
        comparisons=comparisons,
        pair_count=sum(r["pair_count"] for r in all_scores),
        truncated_pairs=sum(r["truncated_pairs"] for r in all_scores),
        max_pair_tokens=max((r["max_pair_tokens"] for r in all_scores), default=0),
        seconds_this_invocation=time.perf_counter() - started,
        gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
        per_query_sha256=digest((output / "per-query.json").read_bytes()),
        limitations=[
            "该下游对照在观察开发集结果后追加，不能当作预注册或独立测试。",
            "单模型 CrossEncoder 未训练；没有回答生成或人工支持关系核验。",
            "2048 是本地 MiniLM tokenizer 单位而非生成模型 token。",
            "不同召回方法有不同候选集合；同一问题同一候选使用共享重排分数。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="固定多个候选池后的 GPU 共享重排对照")
    for name in ("bundle", "dataset-dir", "fusion", "fusion-audit", "model-path", "tokenizer-path", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    result = run(
        args.bundle,
        args.dataset_dir,
        args.fusion,
        args.fusion_audit,
        args.model_path,
        args.tokenizer_path,
        args.output,
        args.batch,
    )
    print(
        {
            k: result[k]
            for k in (
                "questions",
                "pair_count",
                "truncated_pairs",
                "max_pair_tokens",
                "counts",
                "seconds_this_invocation",
            )
        }
    )


if __name__ == "__main__":
    main()
