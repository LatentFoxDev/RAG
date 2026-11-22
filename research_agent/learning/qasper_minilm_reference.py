"""GPU reference for the existing 128-token MiniLM path, not a late-chunking ablation."""

from __future__ import annotations

import argparse
import time
from collections import defaultdict
from pathlib import Path

from research_agent.learning.qasper_diagnose import coverage, digest
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_late_chunking import rrf
from research_agent.learning.qasper_rerank import fingerprint, load_bundle, publish_new, read_json
from research_agent.local_embeddings import WEIGHT_SHA256


def run(bundle, dataset_dir, model_path, output, batch):
    import torch
    from sentence_transformers import SentenceTransformer

    if not torch.cuda.is_available() or type(batch) is not int or batch < 1:
        raise ValueError("参考实验需要 CUDA 和正批量")
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    if summary["split"] != "dev":
        raise ValueError("此参考实验限定开发集")
    filenames = ("model.safetensors", "tokenizer.json", "config.json", "sentence_bert_config.json")
    hashes = {name: digest((model_path / name).read_bytes()) for name in filenames}
    if hashes["model.safetensors"] != WEIGHT_SHA256:
        raise ValueError("MiniLM 权重与现有服务固定模型不一致")
    config = dict(
        dataset_sha256=summary["dataset_sha256"],
        bundle_summary_sha256=digest((bundle / "summary.json").read_bytes()),
        model_sha256=hashes,
        implementation_sha256=digest(Path(__file__).read_bytes()),
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
        batch=batch,
        input="title_newline_chunk_text",
        max_seq_length=128,
        normalize=True,
        candidate_limit=50,
        rrf_constant=60,
    )
    identity = fingerprint(config)
    if output.exists():
        if read_json(output / "protocol.json") != config:
            raise ValueError("恢复协议不匹配")
    else:
        output.mkdir(parents=True, exist_ok=False)
        publish_new(output / "protocol.json", config)
        (output / "papers").mkdir()
    model = SentenceTransformer(
        str(model_path.resolve()), device="cuda", local_files_only=True, trust_remote_code=False
    )
    if model.max_seq_length != 128:
        raise ValueError("模型截断长度与现有服务不一致")
    raw = read_json(dataset_dir / "qasper-dev-v0.3.json")
    qas = {qa["question_id"]: qa for paper in raw.values() for qa in paper["qas"]}
    by_paper, qs = defaultdict(list), defaultdict(list)
    for chunk in corpus.values():
        by_paper[chunk["document_id"]].append(chunk)
    for query in queries:
        qs[query["paper_id"]].append(query)
    started = time.perf_counter()
    for index, pid in enumerate(sorted(raw), 1):
        path = output / "papers" / f"{digest(pid.encode())}.json"
        if path.exists():
            record = read_json(path)
            if record["paper_id"] != pid or record["protocol_sha256"] != identity:
                raise ValueError("逐论文记录身份不匹配")
            continue
        chunks, items = by_paper[pid], qs[pid]
        vectors = model.encode(
            [c["title"] + "\n" + c["text"] for c in chunks],
            batch_size=batch,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        qvectors = model.encode(
            [q["question"] for q in items],
            batch_size=batch,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        scores = (qvectors @ vectors.T).cpu().numpy()
        rows = []
        for j, query in enumerate(items):
            ranks = sorted(range(len(chunks)), key=lambda i: (-float(scores[j, i]), chunks[i]["id"]))
            dense = [chunks[i]["id"] for i in ranks[:50]]
            bm = [c["chunk_id"] for c in query["candidates"]]
            rankings = {"minilm": dense, "rrf_minilm": rrf(bm, dense)}
            hrefs, _ = highlight_references(qas[query["query_id"]], query["reference_sets"], paragraphs[pid])
            metrics = {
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
                    rankings=rankings,
                    metrics=metrics,
                    highlights=highlights,
                )
            )
        publish_new(path, dict(paper_id=pid, protocol_sha256=identity, queries=rows))
        if index % 25 == 0 or index == len(raw):
            print(f"MiniLM 参考：{index}/{len(raw)} 篇", flush=True)
    rows = [
        q
        for pid in sorted(raw)
        for q in read_json(output / "papers" / f"{digest(pid.encode())}.json")["queries"]
    ]
    result = dict(
        protocol_sha256=identity,
        papers=len(raw),
        questions=len(rows),
        eligible=sum(r["eligible"] for r in rows),
        highlight_eligible=sum(r["highlight_eligible"] for r in rows),
        complete_evidence_counts={
            name: {
                str(k): sum(r["metrics"][name][str(k)]["complete_any"] for r in rows if r["eligible"])
                for k in (8, 50)
            }
            for name in ("minilm", "rrf_minilm")
        },
        complete_highlight_counts={
            name: {
                str(k): sum(
                    r["highlights"][name][str(k)]["complete_any"] for r in rows if r["highlight_eligible"]
                )
                for k in (8, 50)
            }
            for name in ("minilm", "rrf_minilm")
        },
        seconds_this_invocation=time.perf_counter() - started,
        limitations=[
            "短输入 MiniLM、标题与池化均不同，只作旧系统参照，不能归因于 Late Chunking。",
            "该模型对超过 128 token 的输入按原服务策略截断；指标不是答案正确率。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="原有短输入模型对照")
    for name in ("bundle", "dataset-dir", "model-path", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    print(run(args.bundle, args.dataset_dir, args.model_path, args.output, args.batch))


if __name__ == "__main__":
    main()
