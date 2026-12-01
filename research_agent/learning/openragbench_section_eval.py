"""Exploratory ranking against automatically section-text-matched PDF pages."""

from __future__ import annotations

import json
import math
from pathlib import Path

from research_agent.learning.openragbench_report import paper_cluster_difference


def page_metrics(items, document_id, relevant_pages, ks=(5, 8, 10, 20)):
    if not relevant_pages:
        raise ValueError("A mapped section must have at least one page")
    seen = set()
    flags = []
    for row in items:
        page = row.get("page_number")
        relevant = row.get("document_id") == document_id and page in relevant_pages and page not in seen
        flags.append(int(relevant))
        if relevant:
            seen.add(page)
    scores = {}
    for k in ks:
        selected = flags[:k]
        hits = sum(selected)
        dcg = sum(value / math.log2(rank + 2) for rank, value in enumerate(selected))
        ideal = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant_pages))))
        scores.update(
            {
                f"hit@{k}": int(bool(hits)),
                f"recall@{k}": hits / len(relevant_pages),
                f"mrr@{k}": next((1 / (rank + 1) for rank, value in enumerate(selected) if value), 0),
                f"ndcg@{k}": dcg / ideal,
            }
        )
    return scores


def evaluate(output: Path):
    sample = json.loads((output / "sample.json").read_text(encoding="utf-8"))
    setup = json.loads((output / "workbench-setup.json").read_text(encoding="utf-8"))
    mapping = json.loads((output / "section-mapping-v2/page-mappings.json").read_text(encoding="utf-8"))
    pages_by_qid = {row["query_id"]: row for row in mapping["mappings"]}
    if set(pages_by_qid) != {q["query_id"] for q in sample["queries"]}:
        raise ValueError("Mapping and sample questions differ")
    rows = []
    for query in sample["queries"]:
        qid = query["query_id"]
        entry = pages_by_qid[qid]
        if entry["paper_id"] != query["document_id"]:
            raise ValueError("Mapped paper and sample differ")
        row = {
            "query_id": qid,
            "paper_id": query["document_id"],
            "group": query["group"],
            "source": query["source"],
            "mapped_pages": entry["matched_pages"],
        }
        path = output / "unified-results" / (qid + ".json")
        if not path.exists():
            rows.append(row)
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        body = result.get("body", {})
        items = body.get("results", [])
        row["status_code"] = result["status_code"]
        if result["status_code"] == 200 and items and entry["matched_pages"]:
            relevant = set(entry["matched_pages"])
            doc = setup["document_ids"][query["document_id"]]
            row["actual"] = page_metrics(items, doc, relevant)
            ranks = [item.get("retrieval_rank") for item in items]
            if (
                body.get("trace", {}).get("multimodal_rerank", {}).get("status") == "completed"
                and all(type(rank) is int for rank in ranks)
                and sorted(ranks) == list(range(1, len(items) + 1))
            ):
                row["before_qwen"] = page_metrics(
                    sorted(items, key=lambda x: x["retrieval_rank"]), doc, relevant
                )
                row["after_qwen"] = row["actual"]
        rows.append(row)
    summaries = {}
    for group in ("all", "text", "visual_source"):
        group_rows = [row for row in rows if group == "all" or row["group"] == group]
        summaries[group] = {}
        for name in ("before_qwen", "after_qwen", "actual"):
            values = [row[name] for row in group_rows if name in row]
            item = {"n": len(values)}
            for metric in ("hit@5", "hit@8", "recall@8", "mrr@10", "ndcg@10"):
                item[metric] = sum(row[metric] for row in values) / len(values) if values else None
            item["hit@8_count"] = sum(row["hit@8"] for row in values)
            summaries[group][name] = item
    return {
        "planned_questions": len(rows),
        "mapped_questions": sum(bool(r["mapped_pages"]) for r in rows),
        "completed_questions": sum("status_code" in r for r in rows),
        "summaries": summaries,
        "paired_delta_ndcg10": paper_cluster_difference(rows, "before_qwen", "after_qwen", "ndcg@10"),
        "limitations": [
            "post-hoc automatic text matching is not a human page/evidence annotation",
            "pages sharing section text may reflect quotations/repetition rather than the section's location",
            "image or table may be on an unmatched page; no visual region labels",
            "the source question/reference labels are synthetic and incomplete",
        ],
        "per_query": rows,
    }
