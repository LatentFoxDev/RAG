"""Offline, paper-scoped QASPER diagnostics; no model calls or production DB access.

Evidence paragraphs are alternative reference sets, not exhaustive relevance labels.
The tokenizer is explicitly supplied and its budget is NOT a provider token estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from research_agent.documents import chunk_text
from research_agent.retrieval import LexicalSnapshot, candidate_pool, rank_pool


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def normalized(text: str) -> str:
    # Deliberately no fuzzy matching, case folding or Unicode compatibility folding.
    return " ".join(text.split())


def paper_chunks(paper_id: str, paper: dict, size: int, overlap: int) -> tuple[list, dict]:
    chunks, paragraphs = [], {}
    for section_no, section in enumerate(paper["full_text"]):
        for paragraph_no, text in enumerate(section["paragraphs"]):
            if not isinstance(text, str):
                raise ValueError("正文段落必须为文本")
            pid = f"{paper_id}:s{section_no}:p{paragraph_no}"
            paragraphs[pid] = text
            for index, chunk in enumerate(chunk_text(text, size, overlap)):
                location = re.search(r"字符 (\d+)–(\d+)$", chunk["locator"])
                if location is None:
                    raise ValueError("分块器未返回可解析的字符位置")
                start, end = int(location[1]) - 1, int(location[2])
                if text[start:end] != chunk["text"]:
                    raise ValueError("分块与原文位置不一致")
                chunks.append(
                    dict(
                        id=f"{pid}:c{index}",
                        document_id=paper_id,
                        title=paper["title"],
                        text=chunk["text"],
                        locator=f"{pid} / {chunk['locator']}",
                        section=section.get("section_name", ""),
                        paragraph_id=pid,
                        start=start,
                        end=end,
                    )
                )
    return chunks, paragraphs


def reference_sets(qa: dict, paragraphs: dict) -> tuple[list, list, bool]:
    lookup = {}
    for pid, text in paragraphs.items():
        if normalized(text):
            lookup.setdefault(normalized(text), []).append(pid)
    valid, audit, states = [], [], set()
    for index, record in enumerate(qa["answers"]):
        answer = record["answer"]
        if type(answer.get("unanswerable")) is not bool:
            raise ValueError("答案缺少有效的 unanswerable 状态")
        states.add(answer["unanswerable"])
        evidence = answer.get("evidence", [])
        if not isinstance(evidence, list) or any(not isinstance(e, str) for e in evidence):
            raise ValueError("证据必须为文本列表")
        evidence = list(dict.fromkeys(normalized(e) for e in evidence))
        groups = [lookup.get(e, []) for e in evidence]
        if answer["unanswerable"]:
            reason = "unanswerable"
        elif not evidence or any(not e for e in evidence):
            reason = "empty_evidence"
        elif any(e.startswith("FLOAT SELECTED") for e in evidence):
            reason = "figure_or_table_required"
        elif any(not group for group in groups):
            reason = "evidence_mapping_failed"
        else:
            reason = "eligible_text_reference"
            valid.append(dict(annotation_index=index, paragraph_alternatives=groups))
        audit.append(
            dict(
                annotation_index=index,
                reason=reason,
                evidence_count=len(evidence),
                mapped_evidence_count=sum(bool(g) for g in groups),
                ambiguous_matches=sum(len(g) > 1 for g in groups),
            )
        )
    return valid, audit, len(states) > 1


def covered_paragraphs(chunks: list, paragraphs: dict, *, visible_only: bool = False) -> set:
    intervals = {}
    for chunk in chunks:
        end = chunk.get("embedding_visible_end", chunk["end"]) if visible_only else chunk["end"]
        intervals.setdefault(chunk["paragraph_id"], []).append((chunk["start"], end))
    covered = set()
    for pid, spans in intervals.items():
        text, cursor, complete = paragraphs[pid], 0, True
        for start, end in sorted(spans):
            if end <= cursor:
                continue
            if text[cursor:start].strip():
                complete = False
                break
            cursor = max(cursor, end)
        if complete and not text[cursor:].strip():
            covered.add(pid)
    return covered


def coverage(references: list, chunks: list, paragraphs: dict, *, visible_only: bool = False) -> dict:
    covered = covered_paragraphs(chunks, paragraphs, visible_only=visible_only)
    rows = []
    for reference in references:
        groups = reference["paragraph_alternatives"]
        hits = sum(bool(covered.intersection(group)) for group in groups)
        rows.append(
            dict(
                annotation_index=reference["annotation_index"],
                covered=hits,
                total=len(groups),
                fraction=hits / len(groups),
                complete=hits == len(groups),
            )
        )
    return dict(
        complete_any=any(r["complete"] for r in rows),
        best_reference_fraction=max((r["fraction"] for r in rows), default=None),
        references=rows,
    )


def render_context(chunks: list) -> str:
    return "\n\n".join(f"[{c['id']}] {c['title']}\n{c['text']}" for c in chunks)


def budget_select(ranked: list, budget: int, counter) -> tuple[list, list, int]:
    """Rank-order whole-chunk packing, skipping chunks that do not fit; no gold input."""
    if type(budget) is not int or budget < 1:
        raise ValueError("上下文预算必须为正整数")
    selected, skipped, used = [], [], 0
    for chunk in ranked:
        cost = counter(render_context([*selected, chunk]))
        if cost <= budget:
            selected.append(chunk)
            used = cost
        else:
            skipped.append(chunk["id"])
    return selected, skipped, used


def paragraph_cover(chunks: list, text: str) -> list | None:
    """Minimum-cardinality interval cover of non-whitespace characters.

    Diagnostic oracle only. Farthest-reaching greedy is exact for these intervals,
    not for token-budget selection or general evidence-set optimization.
    """
    chosen, cursor = [], 0
    while cursor < len(text):
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if cursor == len(text):
            break
        possible = [c for c in chunks if c["start"] <= cursor < c["end"]]
        if not possible:
            return None
        best = min(possible, key=lambda c: (-c["end"], c["id"]))
        chosen.append(best)
        cursor = best["end"]
    return chosen


def candidate_oracle(references, ranked, paragraphs, top_k, budget, counter):
    """Known-label feasibility, never used to select the real context."""
    covers = {}
    pids = {pid for r in references for group in r["paragraph_alternatives"] for pid in group}
    for pid in pids:
        covers[pid] = paragraph_cover([c for c in ranked if c["paragraph_id"] == pid], paragraphs[pid])
    witnesses = []
    for reference in references:
        selected = []
        for group in reference["paragraph_alternatives"]:
            choices = [covers[pid] for pid in group if covers[pid] is not None]
            if not choices:
                break
            selected.extend(min(choices, key=lambda records: (len(records), [c["id"] for c in records])))
        else:
            witnesses.append(selected)
    witness = min(witnesses, key=lambda records: (len(records), [c["id"] for c in records]), default=None)
    return dict(
        uses_gold_labels=True,
        minimum_chunks_for_complete_reference=len(witness) if witness is not None else None,
        possible_with_top_k=witness is not None and len(witness) <= top_k,
        example_ids=[c["id"] for c in witness] if witness is not None else [],
        example_fits_budget=witness is not None and counter(render_context(witness)) <= budget,
        # Failure of the chosen witness to fit is NOT proof all alternatives fail.
        budget_optimality_claimed=False,
    )


def diagnose_question(qa, chunks, paragraphs, snapshot, candidate_limit, top_k, budget, counter):
    pool = candidate_pool(qa["question"], chunks, candidate_limit=candidate_limit, snapshot=snapshot)
    ranked = rank_pool(pool, candidate_limit, "bm25")
    top = ranked[:top_k]
    selected, skipped, used = budget_select(top, budget, counter)
    # Labels are consulted only AFTER all retrieval and selection are complete.
    references, audit, disagreement = reference_sets(qa, paragraphs)
    stages = {
        name: coverage(references, records, paragraphs)
        for name, records in (
            ("chunked", chunks),
            ("candidates", ranked),
            ("top_k", top),
            ("context", selected),
        )
    }
    eligible = bool(references) and not disagreement
    if disagreement:
        failure = "excluded_answerability_disagreement"
    elif not references:
        failure = "excluded_no_mappable_text_reference"
    elif not stages["chunked"]["complete_any"]:
        failure = "source_chunk_coverage_gap"
    elif not stages["candidates"]["complete_any"]:
        failure = "candidate_set_incomplete"
    elif not stages["top_k"]["complete_any"]:
        failure = "top_k_set_incomplete"
    elif not stages["context"]["complete_any"]:
        failure = "budget_set_incomplete"
    else:
        failure = "annotated_set_preserved"
    rank_lookup = {c["id"]: i for i, c in enumerate(ranked, 1)}
    evidence_pids = {pid for r in references for group in r["paragraph_alternatives"] for pid in group}
    return dict(
        query_id=qa["question_id"],
        question=qa["question"],
        eligible_for_primary_summary=eligible,
        answerability_disagreement=disagreement,
        annotation_audit=audit,
        reference_sets=references,
        candidate_oracle=candidate_oracle(references, ranked, paragraphs, top_k, budget, counter),
        stages=stages,
        first_loss_stage=failure,
        candidates=[dict(chunk_id=c["id"], score=c["score"]) for c in ranked],
        candidate_sha256=digest(json.dumps([(c["id"], c["score"]) for c in ranked]).encode()),
        selected_ids=[c["id"] for c in selected],
        budget_skipped_ids=skipped,
        context_budget_units_used=used,
        evidence_chunk_ranks=[
            dict(chunk_id=c["id"], rank=rank_lookup.get(c["id"]))
            for c in chunks
            if c["paragraph_id"] in evidence_pids
        ],
    )


class LocalTokenizer:
    def __init__(self, path: Path, sequence_limit: int):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(path))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.content_limit = sequence_limit - self.tokenizer.num_special_tokens_to_add(False)
        if self.content_limit < 1:
            raise ValueError("编码长度不足以容纳正文 token")
        self.identity = dict(
            file=path.name,
            sha256=digest(path.read_bytes()),
            sequence_limit=sequence_limit,
            content_limit=self.content_limit,
            budget_unit="supplied_local_tokenizer_tokens_not_deepseek_tokens",
        )

    def count(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def annotate(self, chunk: dict):
        prefix = chunk["title"] + "\n"
        encoding = self.tokenizer.encode(prefix + chunk["text"], add_special_tokens=False)
        visible_end = max((end for _, end in encoding.offsets[: self.content_limit]), default=0)
        chunk.update(
            embedding_input_tokens=len(encoding.ids),
            embedding_would_truncate=len(encoding.ids) > self.content_limit,
            embedding_visible_end=chunk["start"] + max(0, min(len(chunk["text"]), visible_end - len(prefix))),
        )


def summarize(rows: list) -> dict:
    eligible = [r for r in rows if r["eligible_for_primary_summary"]]
    return dict(
        questions=len(rows),
        primary_questions=len(eligible),
        first_loss_counts=dict(Counter(r["first_loss_stage"] for r in rows)),
        annotation_counts=dict(Counter(a["reason"] for r in rows for a in r["annotation_audit"])),
        complete_set_counts={
            stage: sum(r["stages"][stage]["complete_any"] for r in eligible)
            for stage in ("chunked", "candidates", "top_k", "context")
        },
        known_label_candidate_oracle=dict(
            possible_with_top_k=sum(r["candidate_oracle"]["possible_with_top_k"] for r in eligible),
            top_k_failures_with_feasible_known_set=sum(
                r["first_loss_stage"] == "top_k_set_incomplete"
                and r["candidate_oracle"]["possible_with_top_k"]
                for r in eligible
            ),
            top_k_failures_requiring_more_chunks=sum(
                r["first_loss_stage"] == "top_k_set_incomplete"
                and not r["candidate_oracle"]["possible_with_top_k"]
                for r in eligible
            ),
        ),
        best_reference_paragraph_coverage={
            stage: sum(r["stages"][stage]["best_reference_fraction"] for r in eligible) / len(eligible)
            if eligible
            else None
            for stage in ("chunked", "candidates", "top_k", "context")
        },
    )


def run_diagnostic(
    dataset_dir: Path,
    output: Path,
    tokenizer,
    *,
    split="dev",
    candidate_limit=50,
    top_k=8,
    budget=2048,
    size=900,
    overlap=120,
):
    if split not in {"train", "dev"}:
        raise ValueError("诊断只允许 train/dev；不读取测试集")
    if not 1 <= top_k <= candidate_limit <= 100 or budget < 1 or not 0 <= overlap < size:
        raise ValueError("候选、Top-K、预算或切分参数无效")
    source = dataset_dir / f"qasper-{split}-v0.3.json"
    raw = source.read_bytes()
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if digest(raw) != manifest["splits"][split]["sha256"]:
        raise ValueError("数据文件 SHA-256 与 manifest 不一致")
    data = json.loads(raw)
    # Refuse overwrites, including accidental selection of the dataset directory.
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    rows, query_ids, truncation = [], set(), Counter()
    corpus_digest = hashlib.sha256()
    with (
        (output / "corpus.jsonl").open("x", encoding="utf-8") as corpus_file,
        (output / "queries.jsonl").open("x", encoding="utf-8") as query_file,
    ):
        for paper_id, paper in sorted(data.items()):
            chunks, paragraphs = paper_chunks(paper_id, paper, size, overlap)
            for chunk in chunks:
                tokenizer.annotate(chunk)
                encoded = json.dumps(chunk, ensure_ascii=False, sort_keys=True) + "\n"
                corpus_file.write(encoded)
                corpus_digest.update(encoded.encode("utf-8"))
                truncation["chunks"] += 1
                truncation["chunks_would_truncate"] += chunk["embedding_would_truncate"]
            snapshot = LexicalSnapshot(chunks)
            for qa in paper["qas"]:
                if qa["question_id"] in query_ids:
                    raise ValueError("重复 question_id")
                query_ids.add(qa["question_id"])
                row = diagnose_question(
                    qa, chunks, paragraphs, snapshot, candidate_limit, top_k, budget, tokenizer.count
                )
                row["paper_id"] = paper_id
                refs = row["reference_sets"]
                row["embedding_visibility_probe"] = coverage(refs, chunks, paragraphs, visible_only=True)
                query_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                rows.append(row)
            if len(rows) % 100 < len(paper["qas"]):
                print(f"已诊断 {len(rows)} 个问题", flush=True)
    summary = dict(
        schema_version=1,
        created_at=datetime.now(UTC).isoformat(),
        dataset_sha256=digest(raw),
        corpus_sha256=corpus_digest.hexdigest(),
        split=split,
        papers=len(data),
        policy=dict(
            task="given_paper_text_evidence_retrieval",
            method="existing_bm25",
            candidate_limit=candidate_limit,
            top_k=top_k,
            context_budget=budget,
            packing="rank_order_skip_nonfitting_whole_chunks",
            chunk_size=size,
            overlap=overlap,
            chunking="existing_chunk_text_with_qasper_paragraph_boundaries",
            tokenizer=tokenizer.identity,
        ),
        **summarize(rows),
        embedding_visibility_probe=dict(
            **truncation,
            complete_reference_sets_visible=sum(
                r["embedding_visibility_probe"]["complete_any"]
                for r in rows
                if r["eligible_for_primary_summary"]
            ),
            actual_embedding_inference=False,
        ),
        seconds=time.perf_counter() - started,
        limitations=[
            "仅统计已标注整段证据的保留，不能等同于答案正确性或必要证据完整性。",
            "不同标注是替代证据集合；完整保留任一集合即计成功，未标注不视为负例。",
            "主汇总排除可回答性冲突及没有可映射纯文本证据的题；所有题保留审计。",
            "有其他不合格标注但至少一套合格纯文本标注的题仍可进入主汇总。",
            "整段覆盖采用非空白字符区间并集；这是严格的段落保留代理，不是句级事实覆盖。",
            "候选 oracle 使用已知标签，只诊断 K 内是否能容纳一套标注证据，不是线上结果或可保证的提升。",
            "编码截断只是 tokenizer 可见范围诊断，没有运行向量检索，不能推断其效果。",
            "预算按指定本地 tokenizer 的完整证据串计数，不是 DeepSeek token，也不是线上默认策略。",
            "使用结构化正文与段落边界，不评估 PDF 解析；未运行生成、重排训练或集合模型。",
        ],
    )
    summary["implementation_sha256"] = {
        name: digest((Path(__file__).resolve().parents[1] / name).read_bytes())
        for name in ("learning/qasper_diagnose.py", "retrieval.py", "documents.py")
    }
    summary["artifact_sha256"] = {
        name: digest((output / name).read_bytes()) for name in ("corpus.jsonl", "queries.jsonl")
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description="QASPER 单论文 BM25 逐阶段诊断，无联网或模型调用")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="必须为尚不存在的新目录")
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--split", choices=["train", "dev"], default="dev")
    parser.add_argument("--sequence-limit", type=int, default=128)
    parser.add_argument("--candidate-limit", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--budget", type=int, default=2048)
    args = parser.parse_args()
    tokenizer = LocalTokenizer(args.tokenizer_json, args.sequence_limit)
    summary = run_diagnostic(
        args.dataset_dir,
        args.output,
        tokenizer,
        split=args.split,
        candidate_limit=args.candidate_limit,
        top_k=args.top_k,
        budget=args.budget,
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("questions", "primary_questions", "first_loss_counts")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
