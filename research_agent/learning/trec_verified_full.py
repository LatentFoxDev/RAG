"""Prepare judged TREC-COVID pairs without treating missing judgments as negatives.

The output is a paper-disjoint, topic-disjoint *judged-pool training dataset*,
not an official full-corpus retrieval benchmark. No model is trained here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from research_agent.retrieval import feature_rows, normalize_text

SEED = "trec-covid-source-and-topic-split-v1"
SPLITS = ("train", "val", "test")


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def topic_split(query_id: str) -> str:
    number = int(query_id)
    if not 1 <= number <= 50:
        raise ValueError("TREC-COVID question ID outside 1-50")
    return "train" if number <= 30 else "val" if number <= 40 else "test"


def text_identity(title: str, text: str) -> str:
    # Group identical abstract text even when records have different titles.
    value = normalize_text(text)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def document_split(identity: str) -> str:
    value = hashlib.sha256(f"{SEED}\0{identity}".encode()).hexdigest()
    bucket = int(value[:8], 16) % 10
    return "train" if bucket < 8 else "val" if bucket == 8 else "test"


def verified_labels(beir: dict, nist: dict) -> tuple[dict, dict]:
    accepted: dict[tuple[str, str], int] = {}
    counts: Counter = Counter()
    for key, label in beir.items():
        if key not in nist:
            counts["absent_in_nist"] += 1
        elif nist[key] != label:
            counts["mismatched"] += 1
        elif label not in (0, 1, 2):
            counts["unknown_or_unsupported_grade"] += 1
        else:
            accepted[key] = label
            counts["verified"] += 1
    return accepted, dict(counts)


def _read_beir(path: Path) -> dict:
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            key = (row["query-id"], row["corpus-id"])
            value = int(row["score"])
            if key in result and result[key] != value:
                raise ValueError(f"conflicting BEIR judgment: {key}")
            result[key] = value
    return result


def _read_nist(path: Path) -> dict:
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            query_id, _, document_id, grade = line.split()
            key, value = (query_id, document_id), int(grade)
            if key in result and result[key] != value:
                raise ValueError(f"conflicting NIST judgment: {key}")
            result[key] = value
    return result


def build_records(queries, documents, judgments, *, max_positive=40, max_negative=80):
    if max_positive < 1 or max_negative < 1 or max_positive + max_negative > 200:
        raise ValueError("per-question candidate limits must be positive and sum to at most 200")
    by_query: dict[str, list] = defaultdict(list)
    counts: Counter = Counter()
    for (qid, docid), label in sorted(judgments.items()):
        if label not in (0, 1, 2):
            raise ValueError("only explicitly judged grades 0, 1, 2 are accepted")
        if qid not in queries or docid not in documents:
            counts["missing_query_or_document"] += 1
            continue
        document = documents[docid]
        title, text = document.get("title") or "", document.get("text") or ""
        if not isinstance(title, str) or not isinstance(text, str) or not text.strip():
            counts["empty_or_invalid_document"] += 1
            continue
        identity = text_identity(title, text)
        split = topic_split(qid)
        if document_split(identity) != split:
            counts["judgment_masked_by_document_split"] += 1
            continue
        by_query[qid].append(dict(id=docid, title=title, text=text, label=label, identity=identity))

    records = []
    identities: dict[str, set[str]] = {split: set() for split in SPLITS}
    query_counts: Counter = Counter()
    for qid, query in sorted(queries.items(), key=lambda item: int(item[0])):
        if not isinstance(query, str) or not query.strip():
            counts["invalid_query"] += 1
            continue
        # Duplicated text with conflicting judgments is ambiguous, not a negative.
        grouped: dict[str, list] = defaultdict(list)
        for candidate in by_query[qid]:
            grouped[candidate["identity"]].append(candidate)
        pool = []
        for candidates in grouped.values():
            grades = {candidate["label"] for candidate in candidates}
            if len(grades) != 1:
                counts["conflicting_duplicate_text_groups"] += 1
                continue
            pool.append(min(candidates, key=lambda candidate: candidate["id"]))
        if not pool:
            counts["queries_without_candidates"] += 1
            continue
        chunks = [dict(id=c["id"], title=c["title"], text=c["text"]) for c in pool]
        scores, _ = feature_rows(query, chunks)
        ranked = sorted(zip(pool, scores, strict=True), key=lambda item: (-item[1], item[0]["id"]))
        positives = [c for c, _ in ranked if c["label"] > 0][:max_positive]
        negatives = [c for c, _ in ranked if c["label"] == 0][:max_negative]
        if not positives or not negatives:
            counts["queries_without_both_judged_classes"] += 1
            continue
        split = topic_split(qid)
        query_counts[split] += 1
        for candidate in [*positives, *negatives]:
            identities[split].add(candidate["identity"])
            records.append(
                dict(
                    query_id=f"trec-covid-{qid}",
                    query=query,
                    id=candidate["id"],
                    title=candidate["title"],
                    text=candidate["text"],
                    label=candidate["label"],
                    split=split,
                    metadata={"source": "BEIR_and_NIST_agree", "document_identity": candidate["identity"]},
                )
            )
            counts[f"{split}_grade_{candidate['label']}"] += 1
    if any(identities[a] & identities[b] for i, a in enumerate(SPLITS) for b in SPLITS[i + 1 :]):
        raise ValueError("document content leaked between splits")
    counts.update({f"{split}_questions": query_counts[split] for split in SPLITS})
    return records, dict(counts)


def prepare(source: Path, output: Path, *, max_positive=40, max_negative=80):
    import pyarrow.parquet as pq

    paths = {
        name: source / name
        for name in ("corpus.parquet", "queries.parquet", "beir-qrels.tsv", "nist-qrels-mirror.txt")
    }
    if output.exists():
        raise FileExistsError("output already exists; never overwrite an experiment")
    labels, label_counts = verified_labels(
        _read_beir(paths["beir-qrels.tsv"]), _read_nist(paths["nist-qrels-mirror.txt"])
    )
    wanted = {docid for _, docid in labels}
    queries = {
        str(row["_id"]): row["text"]
        for row in pq.read_table(paths["queries.parquet"], columns=["_id", "text"]).to_pylist()
    }
    documents = {}
    for batch in pq.ParquetFile(paths["corpus.parquet"]).iter_batches(
        batch_size=8192, columns=["_id", "title", "text"]
    ):
        for row in batch.to_pylist():
            docid = str(row["_id"])
            if docid in wanted:
                if docid in documents:
                    raise ValueError("duplicate corpus document ID")
                documents[docid] = {"title": row["title"], "text": row["text"]}
    records, counts = build_records(
        queries, documents, labels, max_positive=max_positive, max_negative=max_negative
    )
    if any(not counts.get(f"{split}_questions") for split in SPLITS):
        raise ValueError("each split requires at least one query with both judged classes")
    output.mkdir(parents=True, exist_ok=False)
    data_path = output / "examples.jsonl"
    with data_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report = {
        "seed": SEED,
        "training_data_sha256": file_hash(data_path),
        "input_sha256": {name: file_hash(path) for name, path in paths.items()},
        "implementation_sha256": file_hash(Path(__file__)),
        "verified_judgment_counts": label_counts,
        "selected_counts": counts,
        "max_positive": max_positive,
        "max_negative": max_negative,
        "missing_judgments_used_as_negative": False,
        "model_training_performed": False,
        "limitations": [
            "TREC-COVID title/abstract relevance judgments, not QASPER paragraph labels.",
            "Topic and normalized-document splits intentionally mask judgments; not an official benchmark.",
            "Candidate selection uses known judgments; evaluation is on a judged pool, not full-corpus retrieval.",
            "Chinese and cross-lingual fine-tuning are not established by this English biomedical corpus.",
        ],
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Prepare NIST-verified TREC-COVID judged examples without training"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-positive", type=int, default=40)
    parser.add_argument("--max-negative", type=int, default=80)
    args = parser.parse_args()
    report = prepare(args.source, args.output, max_positive=args.max_positive, max_negative=args.max_negative)
    print(json.dumps(report["selected_counts"], ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
