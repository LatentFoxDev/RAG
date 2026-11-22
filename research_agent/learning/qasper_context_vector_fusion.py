"""Train-selected, normalized vector fusion under a frozen context protocol."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from pathlib import Path

from research_agent.learning.qasper_diagnose import coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_late_chunking import Encoder, prepare_paper, rrf
from research_agent.learning.qasper_rerank import (
    fingerprint,
    load_bundle,
    paired_summary,
    publish_new,
    read_json,
)

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
SELECTION_PAPERS = 80
SELECTION_SEED = "qasper-context-fusion-train-papers-20261101-v1"


def blend_scores(independent, contextual, cross_cosine, alpha):
    """Cosine of query and L2-normalized alpha*A + (1-alpha)*B, with normalized A/B."""
    if alpha not in WEIGHTS or not len(independent) == len(contextual) == len(cross_cosine):
        raise ValueError("融合权重或输入长度无效")
    out = []
    for a, b, dot in zip(independent, contextual, cross_cosine, strict=True):
        if any(not math.isfinite(v) for v in (a, b, dot)) or dot < -1.00001 or dot > 1.00001:
            raise ValueError("融合输入包含无效余弦")
        dot = min(1.0, max(-1.0, dot))
        norm2 = alpha**2 + (1 - alpha) ** 2 + 2 * alpha * (1 - alpha) * dot
        if norm2 <= 1e-12:
            raise ValueError("融合向量范数为零")
        out.append((alpha * a + (1 - alpha) * b) / math.sqrt(norm2))
    return out


def train_paper_ids(paper_ids, count):
    if count < 1 or count > len(paper_ids):
        raise ValueError("训练论文数量无效")
    return sorted(paper_ids, key=lambda pid: (digest(f"{SELECTION_SEED}:{pid}".encode()), pid))[:count]


def choose_weight(rows):
    eligible = [r for r in rows if r["highlight_eligible"]]
    if not eligible:
        raise ValueError("没有合格的训练集高亮问题")
    counts = {
        str(a): sum(r["metrics"][str(a)]["8"]["highlight"]["complete_any"] for r in eligible) for a in WEIGHTS
    }
    # Higher independent weight wins exact ties; avoids adopting context with no training gain.
    selected = max(WEIGHTS, key=lambda a: (counts[str(a)], a))
    return selected, counts


def run(bundle, dataset_dir, model_path, source_experiment, output, train_selection, pilot):
    import torch
    import transformers

    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    split = summary["split"]
    if split == "dev" and (pilot is not None or train_selection is None):
        raise ValueError("验证集必须使用完整训练选择结果，不可抽样或现场选参")
    if split == "train" and train_selection is not None:
        raise ValueError("训练集不应加载训练选择结果")
    if pilot is not None and (type(pilot) is not int or not 1 <= pilot <= SELECTION_PAPERS):
        raise ValueError("训练集试运行论文数量无效")
    original_protocol = read_json(source_experiment / "protocol.json")
    original_summary = read_json(source_experiment / "summary.json")
    if (
        original_summary["protocol_sha256"] != fingerprint(original_protocol)
        or original_protocol["implementation_sha256"]
        != digest(Path(__file__).with_name("qasper_late_chunking.py").read_bytes())
        or original_protocol["torch_version"] != torch.__version__
        or original_protocol["transformers_version"] != transformers.__version__
    ):
        raise ValueError("基础实验实现或环境不一致")
    for name, checksum in original_protocol["model_sha256"].items():
        if digest((model_path / name).read_bytes()) != checksum:
            raise ValueError("模型文件与基础实验不一致")
    if split == "dev" and original_protocol["bundle_summary_sha256"] != digest(
        (bundle / "summary.json").read_bytes()
    ):
        raise ValueError("验证集快照与基础实验不一致")
    raw = read_json(dataset_dir / f"qasper-{split}-v0.3.json")
    qas = {qa["question_id"]: qa for paper in raw.values() for qa in paper["qas"]}
    if split == "train":
        paper_ids = train_paper_ids(list(raw), pilot or SELECTION_PAPERS)
        alpha_list = WEIGHTS
        selection_hash, selected_weight = None, None
    else:
        selection = read_json(train_selection / "summary.json")
        selection_protocol = read_json(train_selection / "protocol.json")
        train_raw = (dataset_dir / "qasper-train-v0.3.json").read_bytes()
        train_papers = json.loads(train_raw)
        if (
            selection_protocol["split"] != "train"
            or selection_protocol["pilot"] is not None
            or selection_protocol["paper_count"] != SELECTION_PAPERS
            or selection_protocol["dataset_sha256"] != digest(train_raw)
            or selection_protocol["implementation_sha256"] != digest(Path(__file__).read_bytes())
            or selection_protocol["candidate_weights"] != list(WEIGHTS)
            or selection_protocol["paper_ids"] != train_paper_ids(list(train_papers), SELECTION_PAPERS)
            or set(selection_protocol["paper_ids"]) & set(raw)
            or selection["protocol_sha256"] != fingerprint(selection_protocol)
            or selection["selected_weight"] not in WEIGHTS
            or selection_protocol["source_protocol_sha256"] != fingerprint(original_protocol)
        ):
            raise ValueError("训练集选参结果不完整或不匹配")
        train_rows = []
        for pid in selection_protocol["paper_ids"]:
            saved = read_json(train_selection / "papers" / f"{digest(pid.encode())}.json")
            if saved["paper_id"] != pid or saved["protocol_sha256"] != fingerprint(selection_protocol):
                raise ValueError("训练集逐篇结果不匹配")
            train_rows.extend(saved["queries"])
        checked_weight, checked_counts = choose_weight(train_rows)
        if (
            checked_weight != selection["selected_weight"]
            or checked_counts != selection["train_highlight_at8_counts"]
        ):
            raise ValueError("训练选参无法重算")
        selected_weight = selection["selected_weight"]
        paper_ids = sorted(raw)
        alpha_list = tuple(sorted({0.0, 0.5, 1.0, selected_weight}))
        selection_hash = digest((train_selection / "summary.json").read_bytes())
    config = dict(
        split=split,
        dataset_sha256=summary["dataset_sha256"],
        bundle_summary_sha256=digest((bundle / "summary.json").read_bytes()),
        source_protocol_sha256=fingerprint(original_protocol),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        paper_ids=paper_ids,
        paper_count=len(paper_ids),
        pilot=pilot,
        train_paper_seed=SELECTION_SEED,
        candidate_weights=list(WEIGHTS),
        evaluated_weights=list(alpha_list),
        selected_weight=selected_weight,
        train_selection_sha256=selection_hash,
        selection_objective="train_complete_highlight_at_8_question_count_tie_favors_independent",
        fusion="cosine_query_normalize_alpha_independent_plus_1_minus_alpha_context",
        fixed_reference_weight=0.5,
        rrf_constant=60,
        candidate_limit=50,
    )
    identity = fingerprint(config)
    if output.exists():
        if read_json(output / "protocol.json") != config:
            raise ValueError("继续运行的协议或实现不一致")
    else:
        output.mkdir(parents=True, exist_ok=False)
        publish_new(output / "protocol.json", config)
        (output / "papers").mkdir()
    chunks_by_paper, queries_by_paper = defaultdict(list), defaultdict(list)
    for c in corpus.values():
        chunks_by_paper[c["document_id"]].append(c)
    for q in queries:
        queries_by_paper[q["paper_id"]].append(q)
    encoder = Encoder(model_path, original_protocol["window"], original_protocol["batch"])
    started = time.perf_counter()
    for number, pid in enumerate(paper_ids, 1):
        path = output / "papers" / f"{digest(pid.encode())}.json"
        if path.exists():
            saved = read_json(path)
            if saved["paper_id"] != pid or saved["protocol_sha256"] != identity:
                raise ValueError("已有论文结果身份不匹配")
            continue
        chunks, qs = chunks_by_paper[pid], queries_by_paper[pid]
        ids = [c["id"] for c in chunks]
        if ids:
            text, mapped = prepare_paper(pid, raw[pid], chunks)
            av, bv = encoder.documents(text, mapped)
            qvectors = encoder.questions(qs)
            matrix_a, matrix_b = (torch.stack([values[c] for c in ids]) for values in (av, bv))
            dots = (matrix_a * matrix_b).sum(dim=1).tolist()
        else:
            qvectors, dots, matrix_a, matrix_b = {}, [], None, None
        frozen = {}
        if split == "dev":
            saved = read_json(source_experiment / "papers" / f"{digest(pid.encode())}.json")
            if saved["paper_id"] != pid or saved["protocol_sha256"] != fingerprint(original_protocol):
                raise ValueError("冻结基线身份不匹配")
            frozen = {r["query_id"]: r for r in saved["queries"]}
        rows = []
        for q in qs:
            qid = q["query_id"]
            scores_a, scores_b = (
                ((matrix @ qvectors[qid]).tolist() for matrix in (matrix_a, matrix_b)) if ids else ([], [])
            )
            rankings = {}
            for alpha in alpha_list:
                scores = blend_scores(scores_a, scores_b, dots, alpha)
                rankings[str(alpha)] = [
                    ids[i] for i in sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))[:50]
                ]
            if split == "dev" and (
                rankings["1.0"] != frozen[qid]["rankings"]["independent"]
                or rankings["0.0"] != frozen[qid]["rankings"]["late_chunking"]
            ):
                raise ValueError("无法精确复现冻结独立编码或 Late Chunking 排名")
            bm = [c["chunk_id"] for c in q["candidates"]]
            rankings.update({"rrf_" + name: rrf(bm, ranks) for name, ranks in list(rankings.items())})
            # Freeze all rankings before accessing any evidence labels.
            hrefs, _ = highlight_references(qas[qid], q["reference_sets"], paragraphs[pid])
            metrics = {}
            for name, ranks in rankings.items():
                metrics[name] = {}
                for k in (8, 50):
                    selected = [corpus[c] for c in ranks[:k]]
                    metrics[name][str(k)] = dict(
                        paragraph=coverage(q["reference_sets"], selected, paragraphs[pid]),
                        highlight=highlight_coverage(hrefs, selected, paragraphs[pid]),
                    )
            rows.append(
                dict(
                    query_id=qid,
                    paper_id=pid,
                    eligible=q["eligible_for_primary_summary"],
                    highlight_eligible=q["eligible_for_primary_summary"] and bool(hrefs),
                    rankings=rankings,
                    metrics=metrics,
                )
            )
        publish_new(path, dict(paper_id=pid, protocol_sha256=identity, queries=rows))
        if number % 10 == 0 or number == len(paper_ids):
            print(f"向量融合 {split}: {number}/{len(paper_ids)} 篇", flush=True)
    rows = [
        r
        for pid in paper_ids
        for r in read_json(output / "papers" / f"{digest(pid.encode())}.json")["queries"]
    ]
    if split == "train":
        selected_weight, counts = choose_weight(rows)
    else:
        counts = None
    counts_by_method = {}
    for name in rows[0]["metrics"]:
        counts_by_method[name] = {}
        for field, eligible in (("paragraph", "eligible"), ("highlight", "highlight_eligible")):
            counts_by_method[name][field] = {
                str(k): sum(r["metrics"][name][str(k)][field]["complete_any"] for r in rows if r[eligible])
                for k in (8, 50)
            }
    comparisons = {}
    if split == "dev":
        for weight in sorted({0.5, selected_weight} - {1.0}):
            for prefix in ("", "rrf_"):
                for field, eligible in (("paragraph", "eligible"), ("highlight", "highlight_eligible")):
                    for k in (8, 50):
                        a, b = prefix + "1.0", prefix + str(weight)
                        pairs = [
                            dict(
                                query_id=r["query_id"],
                                paper_id=r["paper_id"],
                                eligible_for_primary_summary=r[eligible],
                                bm25=dict(
                                    context=r["metrics"][a][str(k)][field], context_budget_units_used=0
                                ),
                                cross_encoder=dict(
                                    context=r["metrics"][b][str(k)][field], context_budget_units_used=0
                                ),
                            )
                            for r in rows
                        ]
                        result = paired_summary(pairs)
                        result["methods"] = {
                            a: result["methods"]["bm25"],
                            b: result["methods"]["cross_encoder"],
                        }
                        for v in result["methods"].values():
                            v.pop("mean_context_units")
                        comparisons[f"{prefix}{weight}_{field}_{k}"] = result
    result = dict(
        protocol_sha256=identity,
        papers=len(paper_ids),
        questions=len(rows),
        eligible=sum(r["eligible"] for r in rows),
        highlight_eligible=sum(r["highlight_eligible"] for r in rows),
        selected_weight=selected_weight,
        train_highlight_at8_counts=counts,
        counts=counts_by_method,
        comparisons=comparisons,
        seconds_this_invocation=time.perf_counter() - started,
        gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
        limitations=[
            "未训练新模型：按预定训练集高亮@8选择全局融合权重；验证集已有探索历史。",
            "固定 0.5 是对照，不应事后取代训练集选出的权重；多重比较未经校正。",
            "证据集合代理指标，未测答案正确率或跨论文检索。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="训练集选权重的上下文向量融合")
    for name in ("bundle", "dataset-dir", "model-path", "source-experiment", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--train-selection", type=Path)
    parser.add_argument("--pilot", type=int)
    args = parser.parse_args()
    result = run(
        args.bundle,
        args.dataset_dir,
        args.model_path,
        args.source_experiment,
        args.output,
        args.train_selection,
        args.pilot,
    )
    print(
        {
            k: result[k]
            for k in (
                "papers",
                "questions",
                "eligible",
                "highlight_eligible",
                "selected_weight",
                "train_highlight_at8_counts",
                "counts",
                "seconds_this_invocation",
            )
        }
    )


if __name__ == "__main__":
    main()
