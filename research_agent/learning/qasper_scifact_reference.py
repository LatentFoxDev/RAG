"""Freeze existing SciFact RRF candidates for an exploratory reranker transfer check."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .qasper_domain_data import text_key
from .qasper_hybrid_ce_study import sha256_file


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build(dataset: Path, old_report: Path, qasper: Path, output: Path) -> dict:
    corpus = {row["id"]: row for row in read_jsonl(dataset / "corpus.jsonl")}
    queries = {row["query_id"]: row for row in read_jsonl(dataset / "queries.jsonl")}
    qrels = defaultdict(set)
    for row in read_jsonl(dataset / "qrels.jsonl"):
        if row["label"] > 0:
            qrels[row["query_id"]].add(row["chunk_id"])
    report = json.loads(old_report.read_text(encoding="utf-8"))
    previous = report["results"]["rrf"]["per_query"]
    if len(previous) != len(queries) or {r["query_id"] for r in previous} != set(queries):
        raise ValueError("历史 RRF 排名与 SciFact 问题集合不一致")
    qasper_titles, qasper_abstracts = set(), set()
    for split in ("train", "dev", "test"):
        papers = json.loads((qasper / f"qasper-{split}-v0.3.json").read_text(encoding="utf-8"))
        qasper_titles.update(
            text_key(paper.get("title", "")) for paper in papers.values() if paper.get("title")
        )
        qasper_abstracts.update(
            text_key(paper.get("abstract", "")) for paper in papers.values() if paper.get("abstract")
        )
    exact_title = sum(
        bool(row["title"]) and text_key(row["title"]) in qasper_titles for row in corpus.values()
    )
    exact_abstract = sum(
        bool(row["text"]) and text_key(row["text"]) in qasper_abstracts for row in corpus.values()
    )
    rows = []
    for old in previous:
        qid = old["query_id"]
        ids = [item["chunk_id"] for item in old["ranking"]]
        if len(ids) != 10 or len(set(ids)) != 10 or any(cid not in corpus for cid in ids) or not qrels[qid]:
            raise ValueError("SciFact 固定候选缺失、重复或没有已知证据")
        if any(item["label"] != (1.0 if item["chunk_id"] in qrels[qid] else None) for item in old["ranking"]):
            raise ValueError("历史候选标签与当前 qrels 不一致")
        rows.append(
            {
                "query_id": qid,
                "query": queries[qid]["query"],
                "group_id": old["group_id"],
                "candidate_ids": ids,
                "positive_ids": sorted(qrels[qid]),
                "candidates": [
                    {"id": cid, "title": corpus[cid]["title"], "text": corpus[cid]["text"]} for cid in ids
                ],
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    path = output / "candidates.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    protocol = {
        "source": "previously examined SciFact dev, not an untouched external test",
        "candidate_source": "previously frozen BM25+MiniLM RRF top 10; no oracle injection",
        "queries": len(rows),
        "groups": len({row["group_id"] for row in rows}),
        "corpus_documents": len(corpus),
        "candidate_recall_known": sum(
            len(set(r["candidate_ids"]) & set(r["positive_ids"])) / len(r["positive_ids"]) for r in rows
        )
        / len(rows),
        "files_sha256": {
            name: sha256_file(dataset / name) for name in ("corpus.jsonl", "queries.jsonl", "qrels.jsonl")
        },
        "old_report_sha256": sha256_file(old_report),
        "candidate_sha256": sha256_file(path),
        "qasper_exact_title_overlaps": exact_title,
        "qasper_exact_abstract_overlaps": exact_abstract,
        "limitations": [
            "未检查 DOI、近重复或潜在模型预训练泄漏。",
            "支持和反驳均作为检索相关；未标注文献并不等于负例。",
            "文献摘要与主张核验不同于单论文问题证据定位。",
        ],
    }
    with (output / "protocol.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(protocol, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "old-report", "qasper", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(build(args.dataset, args.old_report, args.qasper, args.output), ensure_ascii=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
