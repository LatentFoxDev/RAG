"""Build question-ranked verbatim windows for the Qwen evidence-context study."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median

from research_agent.evidence import normalize
from scripts.local_vlm_evidence_format import choose_windows
from scripts.prepare_local_vlm_data import digest, jsonl, validate_answer, write_split


def window_row(row, top, prioritize_original=False):
    if row["task"] != "answer" or row["origin"] != "qasper" or row["images"]:
        return row
    payload = row["payload"]
    sources = []
    for source in payload["sources"]:
        if source["kind"] != "page_text":
            sources.append(source)
            continue
        excerpts = choose_windows(payload["question"], source, top)
        if prioritize_original:
            passages = [source["text"], *(part["quote"] for part in source.get("text_evidence", []))]
            excerpts = list(
                dict.fromkeys([*excerpts, *(normalize(value) for value in passages if value.strip())])
            )
        sources.append({**source, "text": "", "text_evidence": [{"quote": excerpt} for excerpt in excerpts]})
    return {**row, "payload": {**payload, "sources": sources}}


def size(sources):
    return sum(len(s["text"]) + sum(len(q["quote"]) for q in s.get("text_evidence", [])) for s in sources)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=3, choices=(2, 3, 4, 6))
    parser.add_argument("--prioritize-original", action="store_true")
    args = parser.parse_args()
    original = list(jsonl(args.data))
    reduced = [window_row(row, args.per_source, args.prioritize_original) for row in original]
    outcomes = Counter()
    sizes = {"original": [], "excerpt": []}
    for left, right in zip(original, reduced, strict=True):
        if left is right:
            continue
        sizes["original"].append(size(left["payload"]["sources"]))
        sizes["excerpt"].append(size(right["payload"]["sources"]))
        if left["target"]["status"] == "answerable":
            outcomes["answerable"] += 1
            outcomes["all_quotes_still_visible"] += validate_answer(
                left["target"], right["payload"]["sources"], []
            )
    if args.out.exists():
        raise FileExistsError(args.out)
    details = {
        **write_split(args.out, reduced),
        "source_sha256": digest(args.data.read_bytes()),
        "prioritize_original": args.prioritize_original,
        "body_evidence": dict(outcomes),
        "median_source_chars": {
            key: median(characters) if characters else 0 for key, characters in sizes.items()
        },
    }
    args.out.with_suffix(".receipt.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
