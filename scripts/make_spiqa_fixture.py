"""Create isolated synthetic data for exercising the complete SPIQA training pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from research_agent.learning.spiqa_ranges import REVISION


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "images").mkdir()
    rows, hashes = {}, {}
    for split_number, split in enumerate(("train", "val", "test")):
        rows[split] = []
        for number in range(4):
            paper = f"999{split_number}.{number:04d}v1"
            question = f"Find synthetic red figure {split_number} {number}?"
            positive, negative = f"{paper}-Figure1.png", f"{paper}-Figure2.png"
            candidates = []
            for index, figure in enumerate((positive, negative)):
                relative = f"images/{figure}"
                path = args.output / relative
                Image.new("RGB", (64, 64), "red" if index == 0 else "blue").save(path, "PNG")
                hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
                candidates.append({"figure": figure, "caption": "synthetic figure", "image": relative})
            qid = hashlib.sha256(f"{paper}\0{question}\0{positive}".encode("utf-8")).hexdigest()
            rows[split].append(
                {
                    "paper_id": paper,
                    "question_id": qid,
                    "question": question,
                    "reference": positive,
                    "candidates": candidates,
                }
            )
    protocol = {
        "dataset": f"google/spiqa@{REVISION}",
        "synthetic_fixture_only": True,
        "questions": {split: len(values) for split, values in rows.items()},
        "sampling": {"eval_max_candidates": 5},
        "candidate_hit": {"val": 4, "test": 4},
    }
    for filename, data in (("plan.json", rows), ("protocol.json", protocol), ("image_sha256.json", hashes)):
        (args.output / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Created synthetic-only data for pipeline debugging.")


if __name__ == "__main__":
    main()
