"""Compare frozen development or test predictions without re-querying any model."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean


def load(directory):
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    rows = {}
    with (directory / "predictions.jsonl").open(encoding="utf-8") as file:
        for line in file:
            item = json.loads(line)
            if item["id"] in rows:
                raise ValueError(f"{directory} has duplicate prediction IDs")
            rows[item["id"]] = item
    return metrics, rows


def group(row):
    if row["task"] == "review":
        return "review-" + row["gold"]["verdicts"][0]["status"]
    if row["gold"]["status"] == "insufficient":
        return "insufficient"
    if row["origin"] == "qasper":
        return "text"
    if row["origin"] == "pdf-zh-caption":
        return "zh-caption"
    return "visual"


def summarize(rows):
    summaries = defaultdict(Counter)
    for row in rows.values():
        for key in ("all", row["task"], group(row)):
            summaries[key]["n"] += 1
            summaries[key].update({k: int(v) for k, v in row["scores"].items()})
    positive = [
        summaries[key]["grounded"] / summaries[key]["n"]
        for key in ("text", "visual", "zh-caption", "insufficient")
        if summaries[key]["n"]
    ]
    supported = summaries["review-supported"]
    unsupported = summaries["review-insufficient"] + summaries["review-contradicted"]
    if not positive or not supported["n"] or not unsupported["n"]:
        raise ValueError("Both QA and review categories must be available")
    review = mean(
        [
            supported["review_correct"] / supported["n"],
            unsupported["review_correct"] / unsupported["n"],
        ]
    )
    score = 0.8 * mean(positive) + 0.2 * review
    return dict(summaries), score


def bootstrap_delta(base, candidate, attr, repetitions):
    per_paper = defaultdict(list)
    for key, left in base.items():
        right = candidate[key]
        if attr in left["scores"] and attr in right["scores"]:
            per_paper[left["paper_id"]].append(int(right["scores"][attr]) - int(left["scores"][attr]))
    pairs = list(per_paper.values())
    if not pairs:
        return None
    data = [(sum(values), len(values)) for values in pairs]
    rng = random.Random(42)
    boot = []
    for _ in range(repetitions):
        draw = rng.choices(data, k=len(data))
        boot.append(sum(d[0] for d in draw) / sum(d[1] for d in draw))
    boot.sort()
    return {
        "delta": sum(d[0] for d in data) / sum(d[1] for d in data),
        "ci95": [boot[int(0.025 * repetitions)], boot[int(0.975 * repetitions)]],
        "papers": len(pairs),
        "rows": sum(d[1] for d in data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    args = parser.parse_args()
    base_metrics, base_rows = load(args.base)
    base_summary, base_score = summarize(base_rows)
    evaluations = {"base": {"name": args.base.name, "counts": base_summary, "selection_score": base_score}}
    for directory in args.candidate:
        if directory.name in evaluations:
            raise ValueError(f"Duplicate evaluation name {directory.name}")
        metrics, rows = load(directory)
        if metrics["data_sha256"] != base_metrics["data_sha256"] or rows.keys() != base_rows.keys():
            raise ValueError("Comparisons require the same frozen examples")
        if any(rows[key]["gold"] != base_rows[key]["gold"] for key in rows):
            raise ValueError("Reference labels changed")
        counts, score = summarize(rows)
        evaluations[directory.name] = {
            "counts": counts,
            "selection_score": score,
            "grounded_delta": bootstrap_delta(base_rows, rows, "grounded", 2000),
            "visible_grounded_delta": bootstrap_delta(base_rows, rows, "visible_grounded", 2000),
        }
    ranking = sorted(evaluations, key=lambda name: (-evaluations[name]["selection_score"], name))
    output = {"data_sha256": base_metrics["data_sha256"], "ranking": ranking, "evaluations": evaluations}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(output, file, ensure_ascii=False, indent=2)
    for name in ranking:
        print(name, f"{evaluations[name]['selection_score']:.4f}")


if __name__ == "__main__":
    main()
