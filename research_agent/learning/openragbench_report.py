"""Auditable aggregation for the frozen Open RAGBench workbench evaluation."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from pathlib import Path

from research_agent.evidence import bind_evidence


def dedup_document_ranking(items):
    return list(dict.fromkeys(item["document_id"] for item in items))


def single_relevant_metrics(ranking, gold):
    try:
        rank = ranking.index(gold) + 1
    except ValueError:
        rank = None
    result = {"rank": rank}
    for k in (1, 5, 10):
        result[f"hit@{k}"] = int(rank is not None and rank <= k)
        result[f"recall@{k}"] = result[f"hit@{k}"]  # Exactly one labelled document per query.
        result[f"mrr@{k}"] = 1 / rank if rank is not None and rank <= k else 0.0
        result[f"ndcg@{k}"] = 1 / math.log2(rank + 1) if rank is not None and rank <= k else 0.0
    return result


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def paper_cluster_difference(rows, left, right, metric, *, seed=42, samples=3000):
    groups = {}
    for row in rows:
        if row.get(left) and row.get(right):
            groups.setdefault(row["paper_id"], []).append(row[right][metric] - row[left][metric])
    if not groups:
        return None
    rng = random.Random(seed)
    papers = sorted(groups)
    values = []
    for _ in range(samples):
        chosen = rng.choices(papers, k=len(papers))
        observations = [value for paper in chosen for value in groups[paper]]
        values.append(sum(observations) / len(observations))
    return {
        "questions": sum(len(v) for v in groups.values()),
        "papers": len(groups),
        "difference": sum(v for group in groups.values() for v in group)
        / sum(len(v) for v in groups.values()),
        "bootstrap_95": [percentile(values, 0.025), percentile(values, 0.975)],
        "seed": seed,
        "resamples": samples,
    }


def summarize_rows(rows):
    metrics = {}
    for method in ("unified_actual_result", "unified_before_qwen", "unified_after_qwen", "chat_context"):
        eligible = [row[method] for row in rows if row.get(method)]
        metrics[method] = {"n": len(eligible)}
        for name in ("hit@1", "hit@5", "hit@10", "recall@5", "mrr@10", "ndcg@10"):
            metrics[method][name] = sum(item[name] for item in eligible) / len(eligible) if eligible else None
        metrics[method]["hit@5_count"] = sum(item["hit@5"] for item in eligible)
    for metric in (
        "context_precision",
        "context_recall",
        "faithfulness",
        "factual_correctness_f1",
        "answer_relevancy",
    ):
        vals = [
            row["ragas"]["scores"][metric]["value"]
            for row in rows
            if row.get("ragas", {}).get("scores", {}).get(metric, {}).get("value") is not None
        ]
        metrics["ragas_" + metric] = {"n": len(vals), "mean": sum(vals) / len(vals) if vals else None}
    visible = [row["ui_visible_hit_at_8_pages"] for row in rows if "ui_visible_hit_at_8_pages" in row]
    metrics["ui_visible_hit_at_8_pages"] = {
        "n": len(visible),
        "count": sum(visible),
        "rate": sum(visible) / len(visible) if visible else None,
    }
    citation_rows = [row for row in rows if "raw_citation_total" in row]
    total = sum(row["raw_citation_total"] for row in citation_rows)
    located = sum(row["raw_citation_located"] for row in citation_rows)
    metrics["citation_location"] = {
        "questions": len(citation_rows),
        "raw_citations": total,
        "located_citations": located,
        "citation_rate": located / total if total else None,
        "questions_all_located_nonempty": sum(
            row["raw_citation_total"] > 0 and row["raw_citation_total"] == row["raw_citation_located"]
            for row in citation_rows
        ),
    }
    return metrics


def aggregate(output: Path):
    sample = json.loads((output / "sample.json").read_text(encoding="utf-8"))
    setup = json.loads((output / "workbench-setup.json").read_text(encoding="utf-8"))
    doc_ids = setup["document_ids"]
    arxiv_by_doc = {value: key for key, value in doc_ids.items()}
    if len(arxiv_by_doc) != len(doc_ids):
        raise ValueError("Duplicate internal document ID")
    rows = []
    for query in sample["queries"]:
        qid, gold = query["query_id"], query["document_id"]
        row = {"query_id": qid, "paper_id": gold, "group": query["group"], "source": query["source"]}
        path = output / "unified-results" / (qid + ".json")
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            row["unified_status_code"] = value["status_code"]
            row["unified_seconds"] = value["seconds"]
            body = value.get("body", {})
            trace = body.get("trace", {})
            row["unified_trace"] = {
                k: trace.get(k)
                for k in (
                    "text_semantic_configured",
                    "visual_used",
                    "text_rerank",
                    "multimodal_rerank",
                    "warnings",
                    "multi_round",
                )
            }
            candidates = body.get("results", [])
            if value["status_code"] == 200 and candidates:
                final = dedup_document_ranking(candidates)
                if not set(final) <= arxiv_by_doc.keys():
                    raise ValueError("Unified retrieval returned an unknown document")
                row["unified_actual_result"] = single_relevant_metrics([arxiv_by_doc[d] for d in final], gold)
                # The UI displays the first eight page/chunk results, not the
                # first eight distinct documents. The request returns twenty
                # solely to inspect the complete Qwen candidate window.
                row["ui_visible_hit_at_8_pages"] = int(
                    any(arxiv_by_doc[item["document_id"]] == gold for item in candidates[:8])
                )
                positions = [item.get("retrieval_rank") for item in candidates]
                if (
                    trace.get("multimodal_rerank", {}).get("status") == "completed"
                    and all(type(position) is int for position in positions)
                    and sorted(positions) == list(range(1, len(candidates) + 1))
                ):
                    row["unified_after_qwen"] = row["unified_actual_result"]
                    before = dedup_document_ranking(
                        sorted(candidates, key=lambda item: item["retrieval_rank"])
                    )
                    row["unified_before_qwen"] = single_relevant_metrics(
                        [arxiv_by_doc[d] for d in before], gold
                    )
        path = output / "chat-results" / (qid + ".json")
        if path.exists():
            value = json.loads(path.read_text(encoding="utf-8"))
            row["chat_status_code"] = value["status_code"]
            row["chat_seconds"] = value["seconds"]
            body = value.get("body", {})
            row["chat_review_status"] = body.get("verification", {}).get("status")
            row["chat_citation_count"] = len(body.get("citations", []))
            capture = value.get("capture", {})
            row["chat_model_tokens"] = sum(call.get("tokens", 0) for call in capture.get("calls", []))
            row["chat_model_attempts"] = sum(call.get("attempts", 0) for call in capture.get("calls", []))
            sources = capture.get("sources", [])
            row["chat_reranker_verified"] = bool(sources) and all(
                source.get("neural_model") for source in sources
            )
            row["chat_history_length"] = capture.get("history_length")
            row["chat_memory_length"] = capture.get("memory_length")
            answer_calls = [call for call in capture.get("calls", []) if call.get("schema") == "AnswerOutput"]
            if len(answer_calls) == 1 and "result" in answer_calls[0]:
                evidence = answer_calls[0]["result"].get("evidence", [])
                row["raw_citation_total"] = len(evidence)
                row["raw_citation_located"] = sum(not bind_evidence([item], sources)[1] for item in evidence)
            inverse = {clone: original for original, clone in value["document_ids"].items()}
            if sources:
                ranked = dedup_document_ranking(sources)
                if not set(ranked) <= inverse.keys():
                    raise ValueError("Chat returned an unknown cloned document")
                row["chat_context"] = single_relevant_metrics(
                    [arxiv_by_doc[inverse[d]] for d in ranked], gold
                )
        path = output / "ragas-results-6000" / (qid + ".json")
        if path.exists():
            row["ragas"] = json.loads(path.read_text(encoding="utf-8"))
        rows.append(row)
    groups = {
        "all": rows,
        "text": [r for r in rows if r["group"] == "text"],
        "visual_source": [r for r in rows if r["group"] == "visual_source"],
    }
    latencies = {}
    for kind in ("unified", "chat"):
        values = [r[kind + "_seconds"] for r in rows if kind + "_seconds" in r]
        latencies[kind] = {
            "n": len(values),
            "p50_seconds": percentile(values, 0.5),
            "p95_seconds": percentile(values, 0.95),
        }
    trace_rows = [r["unified_trace"] for r in rows if "unified_trace" in r]
    rerank_status = Counter((r.get("multimodal_rerank") or {}).get("status", "missing") for r in trace_rows)
    text_rerank_status = Counter((r.get("text_rerank") or {}).get("status", "missing") for r in trace_rows)
    stops = Counter((r.get("multi_round") or {}).get("stop_reason", "missing") for r in trace_rows)
    return {
        "planned_questions": len(sample["queries"]),
        "planned_documents": len(sample["documents"]),
        "completed_unified": sum("unified_status_code" in r for r in rows),
        "completed_chat": sum("chat_status_code" in r for r in rows),
        "completed_ragas": sum("ragas" in r for r in rows),
        "review_status_counts": dict(Counter(r.get("chat_review_status", "missing") for r in rows)),
        "latencies_mixed_load": latencies,
        "chat_model_tokens_recorded": sum(r.get("chat_model_tokens", 0) for r in rows),
        "chat_model_attempts": sum(r.get("chat_model_attempts", 0) for r in rows),
        "unified_text_rerank_status": dict(text_rerank_status),
        "unified_qwen_status": dict(rerank_status),
        "unified_visual_used": sum(bool(r.get("visual_used")) for r in trace_rows),
        "unified_multi_round_stop_reasons": dict(stops),
        "paired_qwen_delta_ndcg10": paper_cluster_difference(
            rows, "unified_before_qwen", "unified_after_qwen", "ndcg@10"
        ),
        "summaries": {name: summarize_rows(value) for name, value in groups.items()},
        "per_query": rows,
    }
