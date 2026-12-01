"""Build multiple same-paper unjudged hard candidates from a frozen train cohort."""

import argparse
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

from research_agent.learning.qasper_hard_negative_audit import assess, refs, rows, sha
from research_agent.learning.qasper_negative_visibility import visible
from research_agent.retrieval import normalize_text


def select_diverse(eligible, count):
    """Use deterministic BM25 order and at most one passage per paragraph."""
    chosen, paragraphs, texts = [], set(), set()
    for score, item in eligible:
        text = normalize_text(item["text"])
        if item["paragraph_id"] in paragraphs or text in texts:
            continue
        chosen.append((score, item))
        paragraphs.add(item["paragraph_id"])
        texts.add(text)
        if len(chosen) == count:
            break
    return chosen


def build(root, output, tokenizer_dir, count=4):
    from transformers import AutoTokenizer

    if output.exists() or count < 1:
        raise ValueError("output exists or invalid candidate count")
    artifacts = root / "artifacts"
    study = artifacts / "qasper-factorial-study-20261106"
    plan_dir = artifacts / "qasper-multipos-plan-20261105-v1"
    corpus_file = artifacts / "qasper-diagnostic-train-20261101-v1" / "corpus.jsonl"
    bundle = json.loads((corpus_file.parent / "summary.json").read_text(encoding="utf8"))
    if bundle["split"] != "train" or sha(corpus_file) != bundle["artifact_sha256"]["corpus.jsonl"]:
        raise ValueError("training corpus identity mismatch")
    spec = importlib.util.spec_from_file_location("train_factorial", study / "train_factorial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plan, manifest = module.old_helpers().load_plan(plan_dir)
    old_neg_path = artifacts / "qasper-hard-negative-audit-20261106-v2" / "hard-negative-pairs.jsonl"
    prior_audit = json.loads((old_neg_path.parent / "audit.json").read_text(encoding="utf8"))
    if (
        sha(old_neg_path) != prior_audit["output_sha256"]
        or sha(plan_dir / "train-plan.jsonl") != prior_audit["source_sha256"]["plan"]
    ):
        raise ValueError("original plan or negatives do not match frozen audit")
    negatives = rows(old_neg_path)
    visibility = json.loads((study / "full-positive-visibility.json").read_text(encoding="utf8"))
    cohort = module.prepare_rows(plan, negatives, visibility, batch_size=8)
    cohort_hash = hashlib.sha256("\n".join(r["query_id"] for r in cohort).encode()).hexdigest()
    if cohort_hash != "caa7070d4fc76e913c6957bf742d3c7690ed5ba35826c6b591ddc52654a7f705":
        raise ValueError("unexpected prior cohort")
    heldout = rows(artifacts / "qasper-domain-heldout-reference-20261102-v1" / "candidates.jsonl")
    if {q["paper_id"] for q in plan} & {q["paper_id"] for q in heldout} or {q["query_id"] for q in plan} & {
        q["query_id"] for q in heldout
    }:
        raise ValueError("training and heldout overlap")
    if sha(tokenizer_dir / "tokenizer.json") != visibility["tokenizer_sha256"]:
        raise ValueError("tokenizer differs from audited BGE tokenizer")
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir), use_fast=True, local_files_only=True)
    if not tok.is_fast:
        raise ValueError("fast tokenizer required")
    by_paper, by_ref = defaultdict(list), defaultdict(dict)
    for item in rows(corpus_file):
        by_paper[item["document_id"]].append(item)
    for q in plan:
        by_ref[q["paper_id"]][q["query_id"]] = refs(q) | {
            x["chunk"]["paragraph_id"] for x in q["positive_candidates"]
        }
    by_query = {q["query_id"]: q for q in plan}
    records, counts = [], Counter()
    for row in cohort:
        q = by_query[row["query_id"]]
        other = set().union(*(v for k, v in by_ref[row["paper_id"]].items() if k != row["query_id"]))
        _, eligible, flags = assess(q, by_paper[row["paper_id"]], other)
        chosen = select_diverse(eligible, count)
        counts["eligible_count_" + str(len(chosen))] += 1
        if len(chosen) != count:
            continue
        items = []
        for score, c in chosen:
            item = {k: c[k] for k in ("id", "title", "text", "paragraph_id")}
            item["bm25_score"] = score
            item["visibility"] = visible(tok, q["query"], item, 512)
            counts["truncated_pairs"] += item["visibility"]["truncated"]
            counts["below_95pct_visible"] += item["visibility"]["visible_fraction"] < 0.95
            items.append(item)
        records.append(
            {
                "query_id": row["query_id"],
                "paper_id": row["paper_id"],
                "query": row["query"],
                "anchor": row["anchor"],
                "alternative": row["alternative"],
                "weak": row["weak"],
                "hard_negatives": items,
                "audit": flags,
            }
        )
    output.mkdir(parents=True, exist_ok=False)
    dest = output / "multi-hard.jsonl"
    with dest.open("x", encoding="utf8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {
        "prior_cohort_questions": len(cohort),
        "questions_with_all_candidates": len(records),
        "requested_candidates": count,
        "counts": dict(counts),
        "cohort_sha256": cohort_hash,
        "plan_sha256": manifest["plan_sha256"],
        "corpus_sha256": sha(corpus_file),
        "tokenizer_sha256": sha(tokenizer_dir / "tokenizer.json"),
        "output_sha256": sha(dest),
        "implementation_sha256": sha(Path(__file__)),
        "limitations": [
            "unjudged passages can still be relevant",
            "BM25 selection does not label true irrelevance",
            "token visibility is not semantic correctness",
            "training cohort selected from 248 prior questions",
        ],
    }
    (output / "audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(summary, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--tokenizer-dir", type=Path, required=True)
    p.add_argument("--count", type=int, default=4)
    a = p.parse_args()
    build(a.root, a.output, a.tokenizer_dir, a.count)


if __name__ == "__main__":
    main()
