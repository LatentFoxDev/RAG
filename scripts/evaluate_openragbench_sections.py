"""Evaluate shared-section-text page proxies without claiming visual gold labels."""

import argparse
import json
from pathlib import Path

from research_agent.learning.openragbench_section_eval import evaluate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--allow-incomplete", action="store_true")
parser.add_argument("--save", type=Path)
args = parser.parse_args()
result = evaluate(args.output)
if not args.allow_incomplete and result["completed_questions"] != result["planned_questions"]:
    raise ValueError("Unified retrieval is incomplete")
if args.save:
    with args.save.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
print(
    json.dumps({key: val for key, val in result.items() if key != "per_query"}, ensure_ascii=False, indent=2)
)
