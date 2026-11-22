"""Build a frozen, paper-disjoint matched random/hard-negative training comparison."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .qasper_domain_data import stable_int
from .qasper_hybrid_ce_study import sha256_file


def read_pairs(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not rows or len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("训练问题为空或存在重复")
    return rows


def build(random_path: Path, hard_path: Path, output: Path) -> dict:
    """Use hard negatives for exactly half of the training questions, selected without relevance labels."""
    random_sha, hard_sha = sha256_file(random_path), sha256_file(hard_path)
    random_rows, hard_rows = read_pairs(random_path), read_pairs(hard_path)
    if sha256_file(random_path) != random_sha or sha256_file(hard_path) != hard_sha:
        raise ValueError("读取过程中训练数据发生变化")
    hard_map = {row["query_id"]: row for row in hard_rows}
    if set(hard_map) != {row["query_id"] for row in random_rows}:
        raise ValueError("随机和困难负例的问题集合不一致")
    papers_by_split = {split: set() for split in ("train", "val", "test")}
    for row in random_rows:
        other = hard_map[row["query_id"]]
        if any(row[key] != other[key] for key in ("query_id", "query", "split", "positive")):
            raise ValueError("两组问题、正例或划分不一致")
        paper = row["metadata"]["paper_id"]
        if row["split"] not in papers_by_split or other["metadata"]["paper_id"] != paper:
            raise ValueError("未知划分或论文来源不一致")
        papers_by_split[row["split"]].add(paper)
        for pair in (row, other):
            if (
                pair["negative"]["metadata"]["paper_id"] != paper
                or pair["positive"]["metadata"]["paper_id"] != paper
                or pair["negative"]["id"] == pair["positive"]["id"]
                or not pair["metadata"].get("negative_is_unjudged")
            ):
                raise ValueError("训练对不满足同论文弱负例协议")
    if any(
        papers_by_split[a] & papers_by_split[b]
        for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("论文出现在多个划分中")
    train = [row for row in random_rows if row["split"] == "train"]
    if not train or len(train) % 2:
        raise ValueError("训练问题数量须为非零偶数")
    selected = {
        row["query_id"]
        for row in sorted(train, key=lambda r: stable_int("matched-half-hard-v1", r["query_id"]))[
            : len(train) // 2
        ]
    }
    output.mkdir(parents=True, exist_ok=False)
    mixed = output / "mixed.jsonl"
    with mixed.open("x", encoding="utf-8", newline="\n") as stream:
        for row in random_rows:
            chosen = hard_map[row["query_id"]] if row["query_id"] in selected else row
            stream.write(json.dumps(chosen, ensure_ascii=False, allow_nan=False) + "\n")
    counts = Counter(("hard" if row["query_id"] in selected else "random") for row in train)
    result = {
        "random_sha256": random_sha,
        "hard_sha256": hard_sha,
        "mixed_sha256": sha256_file(mixed),
        "train_queries": len(train),
        "train_negative_counts": dict(counts),
        "paper_counts": {k: len(v) for k, v in papers_by_split.items()},
        "validation_and_test_negatives": "identical to random baseline",
        "selection": "deterministic SHA-256 ordering of query IDs; no gold labels or model scores used",
        "limitation": "both negative types are unjudged; mixed sampling does not prove they are irrelevant",
    }
    with (output / "manifest.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("random", "hard", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.random, args.hard, args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
