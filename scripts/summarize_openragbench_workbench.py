"""Aggregate saved isolated workbench benchmark records; no model calls."""

import argparse
import json
from pathlib import Path

from research_agent.learning.openragbench_report import aggregate

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", required=True, type=Path)
parser.add_argument("--allow-incomplete", action="store_true")
parser.add_argument("--save", type=Path)
args = parser.parse_args()
result = aggregate(args.output)
if not args.allow_incomplete and any(
    result[name] != result["planned_questions"]
    for name in ("completed_unified", "completed_chat", "completed_ragas")
):
    raise ValueError("Run is incomplete; use --allow-incomplete to inspect partial results")
if args.save:
    with args.save.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, allow_nan=False, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, ensure_ascii=False, indent=2))
