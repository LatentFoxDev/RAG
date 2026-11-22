"""Offline, paper-scoped independent-vs-contextual embedding experiment.

The same token IDs, prefix, checkpoint and content-only pooling are used for
both document representations. Gold evidence is only consulted after ranking.
"""

from __future__ import annotations

import argparse
import bisect
import json
import time
from collections import defaultdict
from pathlib import Path

from research_agent.learning.qasper_diagnose import coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import (
    fingerprint,
    load_bundle,
    paired_summary,
    publish_new,
    read_json,
)


def token_spans(offsets, chunks):
    """Map character intervals to all overlapping tokens; never silently omit text."""
    starts = [a for a, _ in offsets]
    ends = [b for _, b in offsets]
    if any(
        a < 0 or b <= a or (i and (a < starts[i - 1] or b < ends[i - 1])) for i, (a, b) in enumerate(offsets)
    ):
        raise ValueError("token 字符偏移无效")
    result = {}
    for chunk in chunks:
        start, end = chunk["absolute_start"], chunk["absolute_end"]
        first = bisect.bisect_right(ends, start)
        last = bisect.bisect_left(starts, end)
        if not 0 <= first < last <= len(offsets):
            raise ValueError("片段无法映射到 token")
        result[chunk["id"]] = (first, last)
    return result


def context_window(first, last, total, capacity, stride):
    if not 0 <= first < last <= total or capacity < 1 or not 1 <= stride <= capacity:
        raise ValueError("窗口参数无效")
    if last - first > capacity:
        raise ValueError("片段超过上下文容量，拒绝截断")
    center = (first + last) // 2
    start = max(0, min((center // stride) * stride - capacity // 2, max(0, total - capacity)))
    start = min(start, first)
    start = max(start, last - capacity, 0)
    end = min(start + capacity, total)
    if not start <= first < last <= end:
        raise ValueError("上下文未完整覆盖片段")
    return start, end


def prepare_paper(paper_id, paper, chunks):
    parts, positions, cursor = [], {}, 0
    for s, section in enumerate(paper["full_text"]):
        for p, paragraph in enumerate(section["paragraphs"]):
            if parts:
                parts.append("\n\n")
                cursor += 2
            positions[f"{paper_id}:s{s}:p{p}"] = cursor
            parts.append(paragraph)
            cursor += len(paragraph)
    text = "".join(parts)
    mapped = []
    for chunk in chunks:
        base = positions[chunk["paragraph_id"]]
        start, end = base + chunk["start"], base + chunk["end"]
        if text[start:end] != chunk["text"]:
            raise ValueError("片段与上下文原文位置不一致")
        mapped.append({**chunk, "absolute_start": start, "absolute_end": end})
    return text, mapped


def rrf(bm25_ids, dense_ids, limit=50, constant=60):
    scores = defaultdict(float)
    for ranking in (bm25_ids, dense_ids):
        if len(ranking) != len(set(ranking)):
            raise ValueError("融合输入含重复片段")
        for rank, cid in enumerate(ranking, 1):
            scores[cid] += 1 / (constant + rank)
    return sorted(scores, key=lambda cid: (-scores[cid], cid))[:limit]


class Encoder:
    def __init__(self, model_path, window, batch):
        import torch
        from transformers import AutoModel, AutoTokenizer

        if type(batch) is not int or batch < 1:
            raise ValueError("批量大小必须为正整数")
        if not torch.cuda.is_available():
            raise RuntimeError("此实验明确要求 CUDA，未检测到可用 GPU")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, use_fast=True)
        if not self.tokenizer.is_fast:
            raise ValueError("需要支持 offset 的 fast tokenizer")
        self.model = (
            AutoModel.from_pretrained(
                model_path, local_files_only=True, trust_remote_code=False, attn_implementation="sdpa"
            )
            .eval()
            .to("cuda")
        )
        self.window, self.batch = window, batch
        self.prefix_doc = self.tokenizer.encode("search_document: ", add_special_tokens=False)
        self.prefix_query = self.tokenizer.encode("search_query: ", add_special_tokens=False)
        probe = self.tokenizer.encode("alignment probe", add_special_tokens=False)
        if self.tokenizer.encode("alignment probe", add_special_tokens=True) != [
            self.tokenizer.cls_token_id,
            *probe,
            self.tokenizer.sep_token_id,
        ]:
            raise ValueError("模型特殊 token 布局不匹配")
        self.capacity = window - len(self.prefix_doc) - self.tokenizer.num_special_tokens_to_add(False)
        if self.capacity < 1 or window > self.model.config.max_position_embeddings:
            raise ValueError("上下文窗口不受模型支持")

    def encode_batch(self, jobs, prefix):
        """Each job is (content IDs, [(key, first, last), ...])."""
        import torch.nn.functional as F

        results = {}
        for pos in range(0, len(jobs), self.batch):
            batch = jobs[pos : pos + self.batch]
            inputs = [
                [self.tokenizer.cls_token_id, *prefix, *ids, self.tokenizer.sep_token_id] for ids, _ in batch
            ]
            maxlen = max(map(len, inputs))
            ids = self.torch.tensor(
                [row + [self.tokenizer.pad_token_id] * (maxlen - len(row)) for row in inputs], device="cuda"
            )
            mask = self.torch.tensor(
                [[1] * len(row) + [0] * (maxlen - len(row)) for row in inputs], device="cuda"
            )
            with self.torch.inference_mode():
                hidden = self.model(input_ids=ids, attention_mask=mask).last_hidden_state
                for i, (_, spans) in enumerate(batch):
                    for key, first, last in spans:
                        values = hidden[i, 1 + len(prefix) + first : 1 + len(prefix) + last]
                        if values.shape[0] != last - first or not values.numel():
                            raise ValueError("池化区间与模型输出不一致")
                        vector = F.normalize(values.float().mean(dim=0), p=2, dim=0)
                        if not self.torch.isfinite(vector).all() or vector.norm().item() < 0.99:
                            raise ValueError("向量无效")
                        if key in results:
                            raise ValueError("向量 ID 重复")
                        results[key] = vector.cpu()
        return results

    def documents(self, text, chunks):
        encoded = self.tokenizer(
            text, add_special_tokens=False, truncation=False, return_offsets_mapping=True, verbose=False
        )
        ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        spans = token_spans(offsets, chunks)
        independent, grouped = [], defaultdict(list)
        for cid, (first, last) in spans.items():
            if last - first > self.capacity:
                raise ValueError(f"片段超过窗口容量：{cid}")
            independent.append((ids[first:last], [(cid, 0, last - first)]))
            start, end = context_window(first, last, len(ids), self.capacity, max(1, self.capacity // 2))
            grouped[(start, end)].append((cid, first - start, last - start))
        contextual = [(ids[start:end], members) for (start, end), members in sorted(grouped.items())]
        return self.encode_batch(independent, self.prefix_doc), self.encode_batch(contextual, self.prefix_doc)

    def questions(self, queries):
        jobs = []
        for query in queries:
            ids = self.tokenizer.encode(query["question"], add_special_tokens=False, truncation=False)
            if not ids or len(ids) + len(self.prefix_query) + 2 > self.window:
                raise ValueError("问题为空或超出窗口，拒绝截断")
            jobs.append((ids, [(query["query_id"], 0, len(ids))]))
        return self.encode_batch(jobs, self.prefix_query)


def run(bundle, dataset_dir, model_path, output, window, batch, max_papers):
    import torch
    import transformers

    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    if max_papers is not None and (summary["split"] != "train" or max_papers < 1):
        raise ValueError("抽样试运行只允许 train，完整评测不允许截断")
    data = read_json(dataset_dir / f"qasper-{summary['split']}-v0.3.json")
    qas = {qa["question_id"]: qa for paper in data.values() for qa in paper["qas"]}
    filenames = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    )
    model_hashes = {name: digest((model_path / name).read_bytes()) for name in filenames}
    protocol = dict(
        split=summary["split"],
        dataset_sha256=summary["dataset_sha256"],
        bundle_summary_sha256=digest((bundle / "summary.json").read_bytes()),
        model_sha256=model_hashes,
        model_repository="nomic-ai/modernbert-embed-base",
        model_revision="d556a88e332558790b210f7bdbe87da2fa94a8d8",
        implementation_sha256=digest(Path(__file__).read_bytes()),
        supporting_implementation_sha256={
            name: digest((Path(__file__).parent / name).read_bytes())
            for name in ("qasper_diagnose.py", "qasper_highlights.py", "qasper_rerank.py")
        },
        window=window,
        batch=batch,
        max_papers=max_papers,
        pooling="content_tokens_only_both_methods",
        task_prefixes=["search_query: ", "search_document: "],
        context="whole_paper_paragraphs_joined_newlines_centered_quantized_half_window_stride",
        selection="each_chunk_once_full_token_span_no_truncation",
        device="cuda",
        dtype="float32",
        rrf_constant=60,
        candidate_limit=50,
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        transformers_version=transformers.__version__,
    )
    config_id = fingerprint(protocol)
    if output.exists():
        if read_json(output / "protocol.json") != protocol:
            raise ValueError("断点续跑协议或数据身份不匹配")
    else:
        output.mkdir(parents=True, exist_ok=False)
        publish_new(output / "protocol.json", protocol)
        (output / "papers").mkdir()
    grouped_chunks, grouped_queries = defaultdict(list), defaultdict(list)
    for chunk in corpus.values():
        grouped_chunks[chunk["document_id"]].append(chunk)
    for q in queries:
        grouped_queries[q["paper_id"]].append(q)
    papers = sorted(data)
    if max_papers is not None:
        papers = papers[:max_papers]
    encoder = Encoder(model_path, window, batch)
    print(f"CUDA: {torch.cuda.get_device_name(0)}; 窗口 {window}; 论文 {len(papers)}", flush=True)
    started = time.perf_counter()
    for number, pid in enumerate(papers, 1):
        path = output / "papers" / (digest(pid.encode()) + ".json")
        if path.exists():
            saved = read_json(path)
            if saved["paper_id"] != pid or saved["protocol_sha256"] != config_id:
                raise ValueError("续跑文件身份不匹配")
            continue
        chunks, qs = grouped_chunks[pid], grouped_queries[pid]
        text, mapped = prepare_paper(pid, data[pid], chunks)
        independent, contextual = encoder.documents(text, mapped)
        question_vectors = encoder.questions(qs)
        chunk_ids = [c["id"] for c in chunks]
        matrices = {
            name: torch.stack([values[cid] for cid in chunk_ids])
            for name, values in (("independent", independent), ("late_chunking", contextual))
        }
        rows = []
        for query in qs:
            scores = {name: matrix @ question_vectors[query["query_id"]] for name, matrix in matrices.items()}
            rankings = {
                name: sorted(chunk_ids, key=lambda cid: (-float(values[index[cid]]), cid))
                for name, values in scores.items()
                for index in ({cid: i for i, cid in enumerate(chunk_ids)},)
            }
            bm = [c["chunk_id"] for c in query["candidates"]]
            rankings.update({f"rrf_{name}": rrf(bm, ids[:50]) for name, ids in list(rankings.items())})
            rankings["bm25"] = bm
            # Evidence enters only after every ranking is fixed.
            hrefs, _ = highlight_references(qas[query["query_id"]], query["reference_sets"], paragraphs[pid])
            measures = {
                name: {
                    str(k): coverage(query["reference_sets"], [corpus[c] for c in ids[:k]], paragraphs[pid])
                    for k in (8, 50)
                }
                for name, ids in rankings.items()
            }
            highlights = {
                name: {
                    str(k): highlight_coverage(hrefs, [corpus[c] for c in ids[:k]], paragraphs[pid])
                    for k in (8, 50)
                }
                for name, ids in rankings.items()
            }
            rows.append(
                dict(
                    query_id=query["query_id"],
                    paper_id=pid,
                    eligible=query["eligible_for_primary_summary"],
                    highlight_eligible=query["eligible_for_primary_summary"] and bool(hrefs),
                    rankings={name: ids[:50] for name, ids in rankings.items()},
                    metrics=measures,
                    highlights=highlights,
                )
            )
        publish_new(path, dict(paper_id=pid, protocol_sha256=config_id, queries=rows))
        if number % 10 == 0 or number == len(papers):
            print(
                f"完成 {number}/{len(papers)} 篇，显存峰值 {torch.cuda.max_memory_allocated() / 1024**2:.0f} MiB",
                flush=True,
            )
    rows = [
        row
        for pid in papers
        for row in read_json(output / "papers" / (digest(pid.encode()) + ".json"))["queries"]
    ]
    valid = [r for r in rows if r["eligible"]]
    metrics = {
        name: {str(k): sum(r["metrics"][name][str(k)]["complete_any"] for r in valid) for k in (8, 50)}
        for name in ("bm25", "independent", "late_chunking", "rrf_independent", "rrf_late_chunking")
    }
    hvalid = [r for r in rows if r["highlight_eligible"]]
    highlight_counts = {
        name: {str(k): sum(r["highlights"][name][str(k)]["complete_any"] for r in hvalid) for k in (8, 50)}
        for name in metrics
    }
    comparisons = {}
    for metric, eligibility in (("metrics", "eligible"), ("highlights", "highlight_eligible")):
        for prefix in ("", "rrf_"):
            for k in (8, 50):
                pairs = [
                    dict(
                        query_id=r["query_id"],
                        paper_id=r["paper_id"],
                        eligible_for_primary_summary=r[eligibility],
                        bm25=dict(
                            context=r[metric][prefix + "independent"][str(k)], context_budget_units_used=0
                        ),
                        cross_encoder=dict(
                            context=r[metric][prefix + "late_chunking"][str(k)], context_budget_units_used=0
                        ),
                    )
                    for r in rows
                ]
                if any(r["eligible_for_primary_summary"] for r in pairs):
                    compared = paired_summary(pairs)
                    compared["methods"] = {
                        prefix + "independent": compared["methods"]["bm25"],
                        prefix + "late_chunking": compared["methods"]["cross_encoder"],
                    }
                    for values in compared["methods"].values():
                        values.pop("mean_context_units")
                    comparisons[f"{metric}_{prefix}{k}"] = compared
    result = dict(
        protocol_sha256=config_id,
        papers=len(papers),
        questions=len(rows),
        eligible=len(valid),
        highlight_eligible=len(hvalid),
        complete_evidence_counts=metrics,
        complete_highlight_counts=highlight_counts,
        paired_comparisons=comparisons,
        seconds_this_invocation=time.perf_counter() - started,
        gpu_peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2,
        limitations=[
            "已标注完整段落代理指标，不是回答正确率；未标注证据不视为负例。",
            "上下文窗口不含论文标题、章节标题或图表；没有训练模型。",
        ],
    )
    if (output / "summary.json").exists():
        raise FileExistsError("摘要已存在，不覆盖")
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="同模型独立分块与 Late Chunking 对照")
    for name in ("bundle", "dataset-dir", "model-path", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--window", type=int, default=512)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--max-papers", type=int)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                args.bundle,
                args.dataset_dir,
                args.model_path,
                args.output,
                args.window,
                args.batch,
                args.max_papers,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
