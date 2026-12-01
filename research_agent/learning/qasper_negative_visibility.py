"""Audit token-limit visibility of prepared weak/hard negative text, without training."""

import argparse
import json
from pathlib import Path

from research_agent.learning.qasper_hard_negative_audit import rows, sha


def visible(tokenizer, query, item, max_length):
    text = item["text"]
    prefix = item["title"] + "\n"
    doc = prefix + text
    encoded = tokenizer(query, doc, truncation=True, max_length=max_length, return_offsets_mapping=True)
    tokens_all = tokenizer(query, doc, truncation=False)["input_ids"]
    covered = set()
    for sequence, (start, end) in zip(encoded.sequence_ids(), encoded["offset_mapping"], strict=True):
        if sequence == 1:
            covered.update(range(max(0, start - len(prefix)), min(len(text), end - len(prefix))))
    chars = {i for i, c in enumerate(text) if not c.isspace()}
    return {
        "untruncated_tokens": len(tokens_all),
        "encoded_tokens": len(encoded["input_ids"]),
        "truncated": len(tokens_all) > max_length,
        "nonspace_characters": len(chars),
        "visible_nonspace_characters": len(chars & covered),
        "visible_fraction": len(chars & covered) / len(chars) if chars else 1.0,
    }


def run(plan, negatives, audit, tokenizer_dir, out):
    from transformers import AutoTokenizer

    a = json.loads(audit.read_text(encoding="utf-8"))
    if sha(negatives) != a["output_sha256"] or sha(plan) != a["source_sha256"]["plan"]:
        raise ValueError("Frozen negative or plan input mismatch")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), use_fast=True, local_files_only=True)
    if (
        not tokenizer.is_fast
        or sha(tokenizer_dir / "tokenizer.json")
        != "cf44dabfaa82b1276a7af64a2ea2c76c047d560cf7bfb5711d6135382372c93d"
    ):
        raise ValueError("Actual trained BGE fast tokenizer required")
    queries = {q["query_id"]: q for q in rows(plan)}
    data = rows(negatives)
    if len({r["query_id"] for r in data}) != len(data):
        raise ValueError("Duplicate negative pair")
    records = []
    for r in data:
        q = queries[r["query_id"]]
        if q["paper_id"] != r["paper_id"]:
            raise ValueError("Paper mismatch")
        records.append(
            {
                "query_id": r["query_id"],
                "weak": visible(tokenizer, q["query"], r["weak_negative"], 512),
                "hard": visible(tokenizer, q["query"], r["hard_negative"], 512),
            }
        )
    report = {
        "pairs": len(records),
        "tokenizer_sha256": sha(tokenizer_dir / "tokenizer.json"),
        "negative_sha256": sha(negatives),
        "plan_sha256": sha(plan),
        "limitations": [
            "character-offset visibility, not semantic sufficiency or false-negative labels",
            "tokenizer files beyond tokenizer.json and library versions can affect behavior",
        ],
        "arms": {},
    }
    for arm in ("weak", "hard"):
        vals = [r[arm] for r in records]
        report["arms"][arm] = {
            "truncated": sum(x["truncated"] for x in vals),
            "mean_visible_fraction": sum(x["visible_fraction"] for x in vals) / len(vals),
            "at_least_95_percent_visible": sum(x["visible_fraction"] >= 0.95 for x in vals),
            "below_50_percent_visible": sum(x["visible_fraction"] < 0.5 for x in vals),
        }
    if out.exists():
        raise FileExistsError(out)
    out.write_text(
        json.dumps({"summary": report, "per_question": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "negatives", "audit", "tokenizer-dir", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    run(a.plan, a.negatives, a.audit, a.tokenizer_dir, a.output)


if __name__ == "__main__":
    main()
