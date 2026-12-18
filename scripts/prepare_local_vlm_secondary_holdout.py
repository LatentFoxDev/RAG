"""Freeze a second paper-disjoint comparison using stored, versioned evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


def load_rows(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def stable_key(row):
    return hashlib.sha256(f"local-vlm-backbones-v2:{row['id']}".encode()).hexdigest()


def contrast(question_row, evidence_row):
    paper = question_row["paper_id"]
    original = question_row["payload"]["question"]
    if any("\u4e00" <= character <= "\u9fff" for character in original):
        question = f"关于论文 arXiv:{paper}，{original}"
    else:
        question = f"In the scientific paper arXiv:{paper}, {original}"
    sources = [
        {**source, "title": f"arXiv:{evidence_row['paper_id']} · {source['title']}"}
        for source in evidence_row["payload"]["sources"]
    ]
    source_ids = [source["source_id"] for source in sources]
    base = {
        "id": f"holdout-v2:{question_row['id']}:missing-paper",
        "paper_id": paper,
        "origin": "holdout-v2-cross-paper",
        "task": "answer",
        "payload": {"question": question, "sources": sources, "history": []},
        "images": evidence_row["images"],
        "target": {"status": "insufficient", "claims": []},
    }
    review = {
        **base,
        "id": base["id"] + ":review",
        "origin": "review-missing",
        "task": "review",
        "payload": {
            "question": question,
            "sources": sources,
            "answer_claims": [
                {
                    "claim_index": 0,
                    "text": question_row["target"]["claims"][0]["text"],
                    "source_ids": source_ids,
                }
            ],
        },
        "target": {
            "verdicts": [{"claim_index": 0, "status": "insufficient", "reason": "给出的来源来自其他论文。"}]
        },
    }
    return base, review


def verify_pages(rows, directory):
    digests = {}
    for row in rows:
        sources = {source["source_id"]: source for source in row["payload"]["sources"]}
        for source_id, filename in row["images"].items():
            path = (directory / filename).resolve(strict=True)
            if not path.is_relative_to(directory):
                raise ValueError(f"Page artifact outside the dataset: {filename}")
            if path not in digests:
                digests[path] = hashlib.sha256(path.read_bytes()).hexdigest()
            if digests[path] != sources[source_id]["image_sha256"]:
                raise ValueError(f"Page evidence hash differs: {row['id']} {source_id}")
    return len(digests)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    directory = args.data.resolve(strict=True)
    boundaries = ("train.jsonl", "dev.jsonl", "test-screen.jsonl")
    excluded = {row["paper_id"] for name in boundaries for row in load_rows(directory / name)}
    source_test = directory / "test.jsonl"
    originals = [row for row in load_rows(source_test) if row["paper_id"] not in excluded]
    eligible = defaultdict(list)
    for row in sorted(originals, key=stable_key):
        if row["task"] == "answer" and row["target"]["status"] == "answerable":
            eligible[bool(row["images"])].append(row)
    rows = originals.copy()
    pairs = []
    for has_images, count in ((False, 8), (True, 20)):
        candidates = eligible[has_images]
        for index, row in enumerate(candidates[:count]):
            donors = candidates[index + 1 :] + candidates[:index]
            donor = next((other for other in donors if other["paper_id"] != row["paper_id"]), None)
            if donor is None:
                raise ValueError(f"Each modality needs at least two held-out papers: {row['id']}")
            qa, review = contrast(row, donor)
            rows.extend((qa, review))
            pairs.append({"negative": qa["id"], "question_row": row["id"], "evidence_row": donor["id"]})
    rows.sort(key=stable_key)
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate held-out records")
    pages = verify_pages(rows, directory)
    filename = directory / "test-backbones-v2.jsonl"
    with filename.open("x", encoding="utf-8", newline="\n") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "filename": filename.name,
        "sha256": hashlib.sha256(filename.read_bytes()).hexdigest(),
        "source_test_sha256": hashlib.sha256(source_test.read_bytes()).hexdigest(),
        "excluded_paper_splits": list(boundaries),
        "paper_count": len({row["paper_id"] for row in originals}),
        "original_count": len(originals),
        "count": len(rows),
        "counts": dict(Counter(row["task"] for row in rows)),
        "authenticated_images": pages,
        "pairs": pairs,
    }
    with (directory / "test-backbones-v2-manifest.json").open("x", encoding="utf-8") as file:
        json.dump(manifest, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print(filename.name, manifest["count"], manifest["paper_count"], manifest["sha256"])


if __name__ == "__main__":
    main()
