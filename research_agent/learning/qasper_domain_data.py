"""Make matched QASPER positive / weak-negative training variants by paper."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .qasper_highlights import highlight_references
from .qasper_rerank import load_bundle


def canonical_paper(value: str) -> str:
    return re.sub(r"v\d+$", "", value.strip().lower())


def text_key(value: str) -> str:
    return " ".join(value.casefold().split())


def stable_int(*values: str) -> int:
    return int.from_bytes(hashlib.sha256("\0".join(values).encode("utf-8")).digest()[:8], "big")


def split_for_paper(paper: str) -> str:
    bucket = stable_int("qasper-paper-split-42", paper) % 10
    return "val" if bucket == 0 else "test" if bucket == 1 else "train"


def pids_for(query: dict) -> set[str]:
    return {
        pid
        for reference in query["reference_sets"]
        for group in reference["paragraph_alternatives"]
        for pid in group
    }


def near_known_evidence(paragraph_id: str, positive_ids: set[str]) -> bool:
    if paragraph_id in positive_ids:
        return True
    match = re.fullmatch(r"(.+):s(\d+):p(\d+)", paragraph_id)
    if not match:
        raise ValueError("QASPER 段落标识格式无效")
    paper, section, number = match[1], match[2], int(match[3])
    return any(f"{paper}:s{section}:p{other}" in positive_ids for other in (number - 1, number + 1))


def positive_chunk(chunks: list[dict], qa: dict, references: list, paragraphs: dict) -> tuple[dict, str]:
    refs, _ = highlight_references(qa, references, paragraphs)
    spans = [loc for ref in refs for target in ref["targets"] for loc in target["locations"]]

    def coverage(chunk):
        values = [
            max(0, min(chunk["end"], span["end"]) - max(chunk["start"], span["start"]))
            / max(1, span["end"] - span["start"])
            for span in spans
            if span["paragraph_id"] == chunk["paragraph_id"]
        ]
        return max(values, default=0.0)

    best = min(chunks, key=lambda chunk: (-coverage(chunk), -len(chunk["text"]), chunk["id"]))
    return best, "highlight_overlap" if coverage(best) else "annotated_paragraph_chunk"


def build(bundle: Path, dataset_dir: Path, spiqa_dir: Path, output: Path) -> dict:
    summary, corpus, queries, paragraphs = load_bundle(bundle, dataset_dir)
    if summary["split"] != "train":
        raise ValueError("只能从 QASPER train 构建训练数据。")
    qasper = json.loads((dataset_dir / "qasper-train-v0.3.json").read_text(encoding="utf-8"))
    qa_by_id = {qa["question_id"]: qa for paper in qasper.values() for qa in paper["qas"]}
    protected = set()
    for path in ("train_val/SPIQA_val.json", "test-A/SPIQA_testA.json"):
        records = json.loads((spiqa_dir / path).read_text(encoding="utf-8"))
        protected.update(canonical_paper(paper) for paper in records)
    chunks_by_paper = defaultdict(list)
    for chunk in corpus.values():
        chunks_by_paper[chunk["document_id"]].append(chunk)
    question_counts = Counter(
        text_key(row["question"]) for row in queries if row["eligible_for_primary_summary"]
    )
    selected, skipped = [], Counter()
    for row in sorted(queries, key=lambda item: item["query_id"]):
        paper, qid = row["paper_id"], row["query_id"]
        if not row["eligible_for_primary_summary"]:
            skipped["no_unambiguous_mappable_text_evidence"] += 1
            continue
        if canonical_paper(paper) in protected:
            skipped["spiqa_validation_or_test_paper"] += 1
            continue
        if question_counts[text_key(row["question"])] != 1:
            skipped["repeated_normalized_question"] += 1
            continue
        positive_ids = pids_for(row)
        positive_pool = [chunk for chunk in chunks_by_paper[paper] if chunk["paragraph_id"] in positive_ids]
        if not positive_pool:
            skipped["no_positive_chunk"] += 1
            continue
        positive, origin = positive_chunk(
            positive_pool, qa_by_id[qid], row["reference_sets"], paragraphs[paper]
        )
        pool = [
            chunk
            for chunk in chunks_by_paper[paper]
            if not near_known_evidence(chunk["paragraph_id"], positive_ids)
            and text_key(chunk["text"]) != text_key(positive["text"])
        ]
        allowed = {chunk["id"]: chunk for chunk in pool}
        hard_pool = [allowed[item["chunk_id"]] for item in row["candidates"] if item["chunk_id"] in allowed]
        if not pool or not hard_pool:
            skipped["no_safe_weak_negative"] += 1
            continue
        hard = hard_pool[0]
        random_pool = [chunk for chunk in pool if chunk["id"] != hard["id"]] or pool
        random_negative = min(random_pool, key=lambda chunk: stable_int("qasper-random-42", qid, chunk["id"]))
        selected.append(
            {
                "query_id": qid,
                "paper_id": paper,
                "query": row["question"],
                "split": split_for_paper(paper),
                "positive": positive,
                "positive_origin": origin,
                "hard": hard,
                "random": random_negative,
            }
        )
    # Existing four-GPU trainer rejects implicit drop_last. Both variants retain identical queries.
    train = [item for item in selected if item["split"] == "train"]
    drop = len(train) % 4
    if drop:
        drop_ids = {item["query_id"] for item in sorted(train, key=lambda item: item["query_id"])[-drop:]}
        selected = [item for item in selected if item["query_id"] not in drop_ids]
        skipped["global_batch_alignment"] += drop
    if not selected or any(
        not any(item["split"] == split for item in selected) for split in ("train", "val", "test")
    ):
        raise ValueError("构建后缺少独立训练、验证或测试论文。")
    output.mkdir(parents=True, exist_ok=False)
    for variant in ("random", "hard"):
        with (output / f"{variant}.jsonl").open("x", encoding="utf-8") as stream:
            for item in selected:

                def candidate(chunk):
                    return {
                        "id": chunk["id"],
                        "title": chunk["title"],
                        "text": chunk["text"],
                        "metadata": {"paper_id": item["paper_id"], "paragraph_id": chunk["paragraph_id"]},
                    }

                record = {
                    "query_id": item["query_id"],
                    "query": item["query"],
                    "split": item["split"],
                    "positive": candidate(item["positive"]),
                    "negative": candidate(item[variant]),
                    "metadata": {
                        "paper_id": item["paper_id"],
                        "positive_origin": item["positive_origin"],
                        "negative_kind": variant,
                        "negative_is_unjudged": True,
                    },
                }
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    manifest = {
        "source_dataset_sha256": summary["dataset_sha256"],
        "selected_queries": len(selected),
        "split_queries": dict(Counter(item["split"] for item in selected)),
        "split_papers": {
            split: len({item["paper_id"] for item in selected if item["split"] == split})
            for split in ("train", "val", "test")
        },
        "positive_origin": dict(Counter(item["positive_origin"] for item in selected)),
        "excluded": dict(skipped),
        "matching": "same queries, positives, paper-level splits and training pair count in both variants",
        "negatives": "unannotated same-paper passages; adjacent annotated paragraphs excluded; not exhaustive labels",
        "hard": "first non-annotated candidate from frozen BM25 candidate order",
        "random": "deterministic pseudo-random non-annotated passage in the same paper",
        "protected": "SPIQA val and test-A papers excluded after removing arXiv version suffix",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "dataset-dir", "spiqa-dir", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            build(args.bundle, args.dataset_dir, args.spiqa_dir, args.output), ensure_ascii=False, indent=2
        )
    )


if __name__ == "__main__":
    main()
