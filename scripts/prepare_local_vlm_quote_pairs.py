"""Build paired QASPER examples with long and short verbatim citation targets."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from research_agent.evidence import normalize
from research_agent.llm import structured_prompt
from research_agent.schemas import VisualAnswerOutput
from research_agent.visual_answer import ANSWER_TASK
from scripts.prepare_local_vlm_data import digest, jsonl, stable_key, validate_answer, write_split


def shorter_quote(quote: str, answer: str) -> str | None:
    quote, answer = normalize(quote), normalize(answer)
    if not answer or len(answer) > 140:
        return None
    found = re.search(rf"(?<!\w){re.escape(answer)}(?!\w)", quote, re.I)
    if not found:
        return None
    words = list(re.finditer(r"\S+", quote))
    first = next(i for i, word in enumerate(words) if word.end() > found.start())
    last = next(i for i, word in enumerate(words) if word.end() >= found.end())
    left = words[max(first - 2, 0)].start()
    right = words[min(last + 2, len(words) - 1)].end()
    short = quote[left:right]
    if len(short) < 8 or len(short) > 160 or len(short) + 10 >= len(quote):
        return None
    return short


def split_references(claim, source_map):
    options = defaultdict(list)
    for ref in claim["references"]:
        options[ref["source_id"]].append(ref["quote"])
    long_refs, short_refs = [], []
    for sid, quotes in options.items():
        pairs = [(quote, shorter_quote(quote, claim["text"])) for quote in quotes]
        pairs = [(quote, short) for quote, short in pairs if short]
        if not pairs:
            return None
        quote, short = min(pairs, key=lambda pair: (len(pair[1]), len(pair[0]), pair[0]))
        long_refs.append({"source_id": source_map[sid], "quote": quote})
        short_refs.append({"source_id": source_map[sid], "quote": short})
    return {**claim, "references": long_refs}, {**claim, "references": short_refs}


def quote_pair(row):
    if (
        row["task"] != "answer"
        or row["origin"] != "qasper"
        or row.get("answer_type") != "extractive"
        or row["target"]["status"] != "answerable"
        or row["images"]
    ):
        return None
    sources = row["payload"]["sources"].copy()
    random.Random(int(stable_key(row["id"] + "/quote-order"), 16)).shuffle(sources)
    counts = Counter()
    source_map = {}
    for source in sources:
        prefix = source["source_id"][0]
        counts[prefix] += 1
        source_map[source["source_id"]] = f"{prefix}{counts[prefix]}"
    sources = [{**source, "source_id": source_map[source["source_id"]]} for source in sources]
    payload = {**row["payload"], "sources": sources}
    system, prompt = structured_prompt(ANSWER_TASK, payload, VisualAnswerOutput, profile="concise")
    if len(system) + len(prompt) > 7800:
        return None
    references = [split_references(claim, source_map) for claim in row["target"]["claims"]]
    if not references or any(claim is None for claim in references):
        return None
    alternatives = []
    for claims in zip(*references, strict=True):
        target = {**row["target"], "claims": list(claims)}
        if not validate_answer(target, sources, []):
            raise ValueError(f"Invalid reference after changing the order for {row['id']}")
        alternatives.append({**row, "id": row["id"] + ":quote-study", "payload": payload, "target": target})
    return alternatives


def quote_lengths(rows):
    return [
        len(ref["quote"]) for row in rows for claim in row["target"]["claims"] for ref in claim["references"]
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--excluded", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    excluded = {row["paper_id"] for path in args.excluded for row in jsonl(path)}
    paired = [pair for row in jsonl(args.train) if (pair := quote_pair(row))]
    if not paired:
        raise ValueError("No eligible extractive examples with shorter verbatim quotes")
    long, short = map(list, zip(*paired, strict=True))
    papers = {row["paper_id"] for row in long}
    if papers & excluded:
        raise ValueError("Training examples include a development or test paper")
    args.out.mkdir(parents=True, exist_ok=False)
    receipt = {
        "source_sha256": digest(args.train.read_bytes()),
        "source_papers": len(papers),
        "rows": len(paired),
        "arms": {},
    }
    for arm, rows in [("long", long), ("short", short)]:
        receipt["arms"][arm] = {
            **write_split(args.out / f"qasper-quote-{arm}.jsonl", rows),
            "median_quote_chars": median(quote_lengths(rows)),
        }
    summary = json.dumps(receipt, ensure_ascii=False, indent=2)
    (args.out / "quote-pair-manifest.json").write_text(summary + "\n", encoding="utf-8")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
