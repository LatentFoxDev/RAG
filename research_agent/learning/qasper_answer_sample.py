"""Freeze paper-disjoint QASPER QA samples without inspecting retrieval outcomes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from research_agent.learning.qasper_diagnose import digest, paper_chunks, reference_sets
from research_agent.learning.qasper_highlights import highlight_references
from research_agent.learning.qasper_rerank import publish_new, read_json

SEED = "qasper-e2e-answer-paired-20261101-v1"


def ordered(items, namespace):
    return sorted(items, key=lambda item: (digest(f"{SEED}:{namespace}:{item}".encode()), item))


def eligible_questions(pid, paper):
    chunks, paragraphs = paper_chunks(pid, paper, 900, 120)
    if not chunks:
        return []
    eligible = []
    for qa in paper["qas"]:
        refs, _, disagree = reference_sets(qa, paragraphs)
        hrefs, _ = highlight_references(qa, refs, paragraphs)
        if refs and hrefs and not disagree and qa["question"].strip():
            eligible.append(qa["question_id"])
    return eligible


def sample(dataset_dir, previous_protocol, output, split, count):
    if split not in {"train", "test"} or type(count) is not int or not 1 <= count <= 50:
        raise ValueError("只能固定 train/test 的 1 至 50 篇样本")
    manifest = read_json(dataset_dir / "manifest.json")
    all_data = {}
    for name in ("train", "dev", "test"):
        raw = (dataset_dir / f"qasper-{name}-v0.3.json").read_bytes()
        if digest(raw) != manifest["splits"][name]["sha256"]:
            raise ValueError("数据身份不匹配")
        all_data[name] = json.loads(raw)
    for i, left in enumerate(("train", "dev", "test")):
        for right in ("train", "dev", "test")[i + 1 :]:
            if set(all_data[left]) & set(all_data[right]):
                raise ValueError("论文跨划分重叠")
            left_q = {q["question_id"] for p in all_data[left].values() for q in p["qas"]}
            right_q = {q["question_id"] for p in all_data[right].values() for q in p["qas"]}
            if left_q & right_q:
                raise ValueError("问题跨划分重叠")
    old = read_json(previous_protocol)
    previous = set(old["sample"]["ids"])
    if len(previous) != 20 or not previous <= set(all_data["test"]):
        raise ValueError("此前测试论文名单不完整")
    source = all_data[split]
    candidates = set(source) - (previous if split == "test" else set())
    choices, considered = [], 0
    for pid in ordered(candidates, split + ":papers"):
        considered += 1
        valid = eligible_questions(pid, source[pid])
        if valid:
            qid = ordered(valid, split + ":questions:" + pid)[0]
            choices.append(dict(paper_id=pid, query_id=qid))
        if len(choices) == count:
            break
    if len(choices) != count:
        raise ValueError("符合条件的论文不足")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(
        split=split,
        seed=SEED,
        count=count,
        one_question_per_paper=True,
        dataset_sha256=manifest["splits"][split]["sha256"],
        prior_test_protocol_sha256=digest(previous_protocol.read_bytes()),
        previously_used_test_papers=sorted(previous),
        considered_papers=considered,
        selection="hash_order_paper_then_question_with_mappable_text_answer_and_highlights",
        exclusions="unanswerable_disagreement_or_no_mappable_text_highlight_and_empty_papers",
        papers=choices,
        implementation_sha256=digest(Path(__file__).read_bytes()),
        limitations=[
            "仅选已有可映射文本证据的可回答问题，不代表无答案、图表或跨论文任务。",
            "排除了已知先前 20 篇测试论文；不能保证模型预训练从未见过论文。",
            "样本按论文等权，每篇一题；结果不等于整个测试集表现。",
        ],
    )
    publish_new(output / "sample.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description="固定 QASPER 论文隔离问答样本")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--previous-protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "test"], required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    result = sample(args.dataset_dir, args.previous_protocol, args.output, args.split, args.count)
    print({k: result[k] for k in ("split", "count", "considered_papers", "selection")})


if __name__ == "__main__":
    main()
