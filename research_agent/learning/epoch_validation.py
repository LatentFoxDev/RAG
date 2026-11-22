"""Label-isolated, fixed-candidate development metrics for reranker training."""

from __future__ import annotations

import math
from pathlib import Path

from research_agent.learning.data import query_groups
from research_agent.learning.distributed_study import layout, partition, sum_values
from research_agent.learning.evaluate import ranking_metrics
from research_agent.learning.qasper_diagnose import LocalTokenizer, budget_select, coverage
from research_agent.learning.qasper_highlights import highlight_coverage, highlight_references
from research_agent.learning.qasper_hybrid_ce_study import load_reference, score_ranking
from research_agent.learning.qasper_rerank import load_bundle, read_json


def predict_raw(model, pairs: list, batch_size: int) -> list[float]:
    """No evidence annotations or training labels enter the model input."""
    import torch

    if not pairs:
        return []
    with torch.inference_mode():
        scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),
        )
    values = [float(x) for x in scores]
    if len(values) != len(pairs) or not all(math.isfinite(x) for x in values):
        raise ValueError("重排结果数量或分数无效")
    return values


def judged_pool_metrics(model, rows: list, batch_size: int, k: int = 10) -> dict:
    """Rank the same human-judged candidates; scores never see relevance labels."""
    metrics = []
    rank, world, _ = layout()
    for group in partition(query_groups(rows), rank, world):
        pairs = [(row.query, row.title + "\n" + row.text) for row in group]
        scores = predict_raw(model, pairs, batch_size)
        ordered = sorted(range(len(group)), key=lambda i: (-scores[i], group[i].id))
        metrics.append(ranking_metrics([row.label for row in group], ordered, k))
    names = (f"ndcg@{k}", f"mrr@{k}", f"recall@{k}")
    totals = sum_values([float(len(metrics)), *[sum(row[name] for row in metrics) for name in names]])
    if not totals[0]:
        raise ValueError("人工标注的验证候选池为空")
    return {
        "queries": int(totals[0]),
        **{name: totals[index + 1] / totals[0] for index, name in enumerate(names)},
    }


class QasperEvidenceValidator:
    """Evaluate CE Top-8 on frozen RRF candidates, with the existing context budget."""

    def __init__(self, bundle: Path, dataset_dir: Path, reference: Path, tokenizer_json: Path, *, sample=0):
        self.bundle = bundle
        self.summary, self.corpus, queries, self.paragraphs = load_bundle(bundle, dataset_dir)
        if self.summary["split"] != "dev" or type(sample) is not int or sample < 0:
            raise ValueError("只允许 QASPER dev；sample 必须为非负整数")
        self.tokenizer = LocalTokenizer(tokenizer_json, 128)
        if self.tokenizer.identity != self.summary["policy"]["tokenizer"]:
            raise ValueError("验证的上下文预算 tokenizer 与冻结基线不一致")
        self.candidates, self.reference_digest = load_reference(
            reference, self.summary, bundle, queries, self.corpus
        )
        ordered = sorted(queries, key=lambda q: q["query_id"])
        self.total_queries = len(ordered)
        self.queries = ordered[:sample] if sample else ordered
        self.partial_debug_only = bool(sample)
        source = read_json(dataset_dir / "qasper-dev-v0.3.json")
        self.qas = {qa["question_id"]: qa for paper in source.values() for qa in paper["qas"]}

    def evaluate(self, model, batch_size: int) -> dict:
        paragraph_total = paragraph_complete = highlight_total = highlight_complete = 0
        fraction_total = 0.0
        pairs_count = 0
        rank, world, _ = layout()
        for query in partition(self.queries, rank, world):
            if not query["eligible_for_primary_summary"]:
                continue
            qid, paper_id = query["query_id"], query["paper_id"]
            ids = self.candidates[qid]
            chunks = [self.corpus[cid] for cid in ids]
            pairs = [(query["question"], chunk["title"] + "\n" + chunk["text"]) for chunk in chunks]
            scores = predict_raw(model, pairs, batch_size)
            pairs_count += len(pairs)
            ranking = score_ranking(ids, scores)
            ranked_chunks = [self.corpus[row["chunk_id"]] for row in ranking[:8]]
            selected, _, _ = budget_select(
                ranked_chunks, self.summary["policy"]["context_budget"], self.tokenizer.count
            )
            # Gold labels are read only after all predictions and selection have finished.
            refs = query["reference_sets"]
            para_result = coverage(refs, selected, self.paragraphs[paper_id])
            paragraph_total += 1
            paragraph_complete += int(para_result["complete_any"])
            fraction_total += para_result["best_reference_fraction"]
            highlights, _ = highlight_references(self.qas[qid], refs, self.paragraphs[paper_id])
            if highlights:
                highlight_result = highlight_coverage(highlights, selected, self.paragraphs[paper_id])
                highlight_total += 1
                highlight_complete += int(highlight_result["complete_any"])
        totals = sum_values(
            [
                paragraph_total,
                paragraph_complete,
                fraction_total,
                highlight_total,
                highlight_complete,
                pairs_count,
            ]
        )
        (
            paragraph_total,
            paragraph_complete,
            fraction_total,
            highlight_total,
            highlight_complete,
            pairs_count,
        ) = totals
        if not paragraph_total:
            raise ValueError("验证样本没有可映射段落证据，无法计算模型选择指标")
        return dict(
            questions=len(self.queries),
            paragraph_eligible=int(paragraph_total),
            paragraph_complete_count=int(paragraph_complete),
            paragraph_complete_rate=paragraph_complete / paragraph_total,
            paragraph_mean_fraction=fraction_total / paragraph_total,
            highlight_eligible=int(highlight_total),
            highlight_complete_count=int(highlight_complete),
            highlight_complete_rate=highlight_complete / highlight_total if highlight_total else None,
            pairs=int(pairs_count),
            partial_debug_only=self.partial_debug_only,
        )
