"""Audit frozen sample, retrieval pools, reranking and context without model calls."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from research_agent.learning.qasper_answer_sample import eligible_questions, ordered
from research_agent.learning.qasper_diagnose import (
    LocalTokenizer,
    budget_select,
    coverage,
    digest,
    paper_chunks,
    reference_sets,
)
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_rerank import fingerprint, publish_new, read_json


def audit(dataset_dir, sample_dir, study_dir, previous_protocol, retrieval, tokenizer_path, output):
    sample, study = read_json(sample_dir / "sample.json"), read_json(study_dir / "protocol.json")
    protocol, report = read_json(retrieval / "protocol.json"), read_json(retrieval / "summary.json")
    raw = (dataset_dir / "qasper-test-v0.3.json").read_bytes()
    if (
        sample["split"] != "test"
        or sample["count"] != 30
        or digest(raw) != sample["dataset_sha256"]
        or study["sample_sha256"] != digest((sample_dir / "sample.json").read_bytes())
        or study["status"] != "frozen_before_test_retrieval_and_answers"
        or sample["prior_test_protocol_sha256"] != digest(previous_protocol.read_bytes())
        or report["protocol_sha256"] != fingerprint(protocol)
        or protocol["sample_sha256"] != digest((sample_dir / "sample.json").read_bytes())
        or report["prepared_sha256"] != digest((retrieval / "prepared.json").read_bytes())
    ):
        raise ValueError("研究协议、样本或检索结果身份不一致")
    for name, sha in study["code_sha256"].items():
        if digest((Path(__file__).parent / name).read_bytes()) != sha:
            raise ValueError("冻结之后实验代码发生变化")
    data = json.loads(raw)
    previous = set(read_json(previous_protocol)["sample"]["ids"])
    if len(previous) != 20 or previous != set(sample["previously_used_test_papers"]):
        raise ValueError("历史测试论文排除名单不一致")
    reconstructed = []
    for pid in ordered(set(data) - previous, "test:papers"):
        valid = eligible_questions(pid, data[pid])
        if valid:
            reconstructed.append(dict(paper_id=pid, query_id=ordered(valid, "test:questions:" + pid)[0]))
        if len(reconstructed) == sample["count"]:
            break
    if reconstructed != sample["papers"] or len({x["paper_id"] for x in reconstructed}) != 30:
        raise ValueError("冻结样本不是预定抽样结果")
    tokenizer = LocalTokenizer(tokenizer_path, 128)
    reference_path = (
        Path(__file__).resolve().parents[2] / "artifacts/qasper-fusion-rerank-dev-20261101-v1/protocol.json"
    )
    if tokenizer.identity != read_json(reference_path)["tokenizer"]:
        raise ValueError("预算 tokenizer 身份不匹配")
    rows = read_json(retrieval / "prepared.json")
    if len(rows) != 30 or [(x["paper_id"], x["query_id"]) for x in rows] != [
        (x["paper_id"], x["query_id"]) for x in reconstructed
    ]:
        raise ValueError("检索输出不完整或乱序")
    counts = {a: dict(paragraph=0, highlight=0) for a in ("independent", "fusion")}
    total_pairs = 0
    for r in rows:
        pid, qid = r["paper_id"], r["query_id"]
        qa = next(q for q in data[pid]["qas"] if q["question_id"] == qid)
        chunks, paragraphs = paper_chunks(pid, data[pid], 900, 120)
        index = {c["id"]: c for c in chunks}
        if r["question"] != qa["question"] or r["protocol_sha256"] != fingerprint(protocol):
            raise ValueError("问题身份不一致")
        pools = {a: r["arms"][a]["candidate_ids"] for a in counts}
        union = {cid for ids in pools.values() for cid in ids}
        if set(r["scores"]) != union or len(union) != r["pair_count"] or r["max_pair_tokens"] > 512:
            raise ValueError("共享分数不完整或重排器输入截断")
        if any(type(s) not in (int, float) or not math.isfinite(s) for s in r["scores"].values()):
            raise ValueError("重排分数无效")
        refs, _, disagree = reference_sets(qa, paragraphs)
        hrefs, _ = highlight_references(qa, refs, paragraphs)
        if disagree or not refs or not hrefs:
            raise ValueError("样本资格不一致")
        for a, ids in pools.items():
            if (
                len(ids) != len(set(ids))
                or len(ids) != min(50, len(chunks))
                or any(cid not in index for cid in ids)
            ):
                raise ValueError("候选越界或不完整")
            ranked = sorted(ids, key=lambda cid: (-r["scores"][cid], cid))[:8]
            selected, skipped, used = budget_select([index[cid] for cid in ranked], 2048, tokenizer.count)
            expected_chunks = [
                {
                    k: c[k]
                    for k in ("id", "document_id", "paragraph_id", "title", "text", "locator", "start", "end")
                }
                for c in selected
            ]
            if (
                r["arms"][a]["rerank_top8"] != ranked
                or r["arms"][a]["selected"] != expected_chunks
                or r["arms"][a]["skipped_ids"] != skipped
                or r["arms"][a]["context_units"] != used
            ):
                raise ValueError("重排或上下文打包无法重算")
            counts[a]["paragraph"] += coverage(refs, selected, paragraphs)["complete_any"]
            counts[a]["highlight"] += highlight_coverage(hrefs, selected, paragraphs)["complete_any"]
        total_pairs += len(union)
    if total_pairs != report["total_pair_count"]:
        raise ValueError("问题片段对数量不一致")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        status="passed",
        questions=len(rows),
        total_pairs=total_pairs,
        evidence_counts=counts,
        sample_sha256=digest((sample_dir / "sample.json").read_bytes()),
        retrieval_sha256=digest((retrieval / "summary.json").read_bytes()),
        study_sha256=digest((study_dir / "protocol.json").read_bytes()),
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "重算来源、固定候选后的排序和预算，不独立重跑向量模型与 CrossEncoder。",
            "段落和高亮是标注覆盖代理，不是最终回答正确性。",
        ],
    )
    publish_new(output / "verification.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="核验问答样本与离线检索结果")
    for name in (
        "dataset-dir",
        "sample-dir",
        "study-dir",
        "previous-protocol",
        "retrieval",
        "tokenizer-path",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = audit(
        args.dataset_dir,
        args.sample_dir,
        args.study_dir,
        args.previous_protocol,
        args.retrieval,
        args.tokenizer_path,
        args.output,
    )
    print({k: result[k] for k in ("status", "questions", "total_pairs", "evidence_counts")})


if __name__ == "__main__":
    main()
