"""Train-only, unjudged hard-candidate review queue; never invents negative labels."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest, normalized
from research_agent.learning.qasper_rerank import load_bundle, publish_new, read_json


def known_evidence_paragraphs(qa, paragraphs):
    texts = {
        normalized(text)
        for record in qa["answers"]
        for text in record["answer"].get("evidence", [])
        if text.strip() and not normalized(text).startswith("FLOAT SELECTED")
    }
    # Include textual evidence even from a mixed figure/text annotation that is
    # ineligible for the text-only metric. It must never become a hard negative.
    return {pid for pid, text in paragraphs.items() if normalized(text) in texts}


def export_queue(bundle, dataset_dir, output, per_query=5):
    if type(per_query) is not int or not 1 <= per_query <= 20:
        raise ValueError("每题审阅候选数量必须为 1 至 20")
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    if summary["split"] != "train":
        raise ValueError("训练审阅队列只接受 train，禁止使用 dev/test 案例训练")
    source = read_json(dataset_dir / "qasper-train-v0.3.json")
    manifest = read_json(dataset_dir / "manifest.json")
    raw_dev = (dataset_dir / "qasper-dev-v0.3.json").read_bytes()
    if digest(raw_dev) != manifest["splits"]["dev"]["sha256"]:
        raise ValueError("验证集身份不一致，无法检查论文与问题隔离")
    dev = json.loads(raw_dev)
    dev_qids = {qa["question_id"] for paper in dev.values() for qa in paper["qas"]}
    if set(source) & set(dev) or {q["query_id"] for q in queries} & dev_qids:
        raise ValueError("训练集与验证集论文或问题重叠")
    qa_index = {qa["question_id"]: qa for paper in source.values() for qa in paper["qas"]}
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (
        (output / "review-queue.jsonl").open("x", encoding="utf-8") as queue_file,
        (output / "query-evidence.jsonl").open("x", encoding="utf-8") as evidence_file,
    ):
        for query in queries:
            counts["questions"] += 1
            if not query["eligible_for_primary_summary"]:
                counts["excluded_questions"] += 1
                continue
            qid, pid = query["query_id"], query["paper_id"]
            counts["eligible_questions"] += 1
            known = known_evidence_paragraphs(qa_index[qid], paragraphs[pid])
            evidence_file.write(
                json.dumps(
                    dict(
                        query_id=qid,
                        paper_id=pid,
                        split="train",
                        question=query["question"],
                        reference_sets=query["reference_sets"],
                        known_evidence_paragraphs={p: paragraphs[pid][p] for p in sorted(known)},
                        label_source="original_qasper_annotations_not_new_human_review",
                    ),
                    ensure_ascii=False,
                )
                + "\n"
            )
            proposals = []
            for rank, candidate in enumerate(query["candidates"], 1):
                chunk = corpus[candidate["chunk_id"]]
                if chunk["paragraph_id"] in known:
                    counts["known_evidence_candidates_excluded"] += 1
                    continue
                proposals.append((rank, candidate, chunk))
            counts["unjudged_candidates_available"] += len(proposals)
            counts["questions_without_unjudged_candidates"] += not proposals
            for rank, candidate, chunk in proposals[:per_query]:
                record = dict(
                    query_id=qid,
                    paper_id=pid,
                    split="train",
                    question=query["question"],
                    candidate={
                        k: chunk[k]
                        for k in ("id", "title", "text", "locator", "paragraph_id", "start", "end")
                    },
                    bm25_rank=rank,
                    bm25_score=candidate["score"],
                    status="unjudged_candidate_not_a_negative",
                    relevance=None,
                    review_reason="",
                    reviewer="",
                    review_status="pending",
                    training_use_allowed=False,
                    candidate_pool_sha256=query["candidate_sha256"],
                )
                queue_file.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                counts["review_candidates"] += 1
    result = dict(
        split="train",
        per_query=per_query,
        counts=dict(counts),
        dataset_sha256=summary["dataset_sha256"],
        dev_identity_sha256=digest(raw_dev),
        bundle_summary_sha256=digest((bundle / "summary.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        artifact_sha256={
            name: digest((output / name).read_bytes())
            for name in ("review-queue.jsonl", "query-evidence.jsonl")
        },
        negative_labels_created=0,
        model_training_performed=False,
        limitations=[
            "仅导出 BM25 靠前的未标注候选，不是人工核实难负例，也未运行教师模型判定。",
            "排除全部原标注可映射的文本证据段落，包含混合图表标注中的文本证据。",
            "未标注仍可能支持答案；当前队列不能直接交给二元训练器。",
            "验证集只读取身份以验证论文与问题隔离，不用其案例构造训练队列；不读取测试集。",
        ],
    )
    publish_new(output / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="QASPER 训练集未标注难候选审阅队列")
    for name in ("bundle", "dataset-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--per-query", type=int, default=5)
    args = parser.parse_args()
    result = export_queue(args.bundle, args.dataset_dir, args.output, args.per_query)
    print(json.dumps(result["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
