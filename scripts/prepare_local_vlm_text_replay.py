"""Select unused QASPER supervision from the frozen training split."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from research_agent.evidence import normalize
from research_agent.llm import structured_prompt
from research_agent.schemas import VisualAnswerOutput, VisualAnswerReviewOutput
from research_agent.visual_answer import ANSWER_TASK, REVIEW_TASK, _bind_claims

QUOTAS = {"answerable": 72, "insufficient": 48, "supported": 22, "unsupported": 18}


def load(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def category(row):
    if row["images"]:
        return None
    if row["task"] == "answer" and row["origin"] == "qasper":
        return row["target"]["status"]
    if row["task"] == "review":
        statuses = {verdict["status"] for verdict in row["target"]["verdicts"]}
        return "supported" if statuses == {"supported"} else "unsupported"
    return None


def select(dataset, existing_ids):
    eligible = {group: [] for group in QUOTAS}
    for row in dataset:
        group = category(row)
        if group is None or row["id"] in existing_ids:
            continue
        schema, task = (
            (VisualAnswerOutput, ANSWER_TASK)
            if row["task"] == "answer"
            else (VisualAnswerReviewOutput, REVIEW_TASK)
        )
        system, prompt = structured_prompt(task, row["payload"], schema, profile="concise")
        if len(system) + len(prompt) > 7200:
            continue
        exact = False
        if group == "answerable":
            target = VisualAnswerOutput.model_validate(row["target"])
            claims, _, _, rejected = _bind_claims(target, row["payload"]["sources"], [])
            if rejected or len(claims) != len(target.claims):
                continue
            exact = all(
                any(normalize(claim.text) in normalize(ref.quote) for ref in claim.references)
                for claim in target.claims
            )
        stable = hashlib.sha256(("local-text-replay-v1/" + row["id"]).encode()).hexdigest()
        eligible[group].append((not exact, stable, row))
    picked = []
    for group, quota in QUOTAS.items():
        picked.extend(row for _, _, row in sorted(eligible[group])[:quota])
    return sorted(picked, key=lambda row: row["id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("train", "prior", "dev", "test", "out", "receipt"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    train, prior = load(args.train), load(args.prior)
    picked = select(train, {row["id"] for row in prior})
    heldout = {row["paper_id"] for row in load(args.dev) + load(args.test)}
    papers = {row["paper_id"] for row in picked}
    if papers & heldout:
        raise ValueError("An additional training paper is in the development or test split")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as file:
        for row in picked:
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    summary = {
        "rows": len(picked),
        "groups": Counter(category(row) for row in picked),
        "training_papers": len(papers),
        "source_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
        "prior_sha256": hashlib.sha256(args.prior.read_bytes()).hexdigest(),
        "replay_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    with args.receipt.open("x", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
