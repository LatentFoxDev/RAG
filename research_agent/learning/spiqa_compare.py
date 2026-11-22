"""Compare SPIQA rankers on identical frozen candidates, with paper bootstrap."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .spiqa_evaluate import write_results
from .spiqa_metrics import measure, paired_paper_bootstrap, summarize
from .spiqa_study_data import load_study, sha256_file


def caption_bm25_baseline(study: Path, qasper: Path, split: str, output: Path) -> dict:
    rows, identity = load_study(study, qasper, verify_images=True)
    if split not in {"val", "test"}:
        raise ValueError("基线只能在固定验证集或测试集上计算")
    measured = [measure(row, [-float(i) for i, _ in enumerate(row["candidates"])]) for row in rows[split]]
    output.mkdir(parents=True, exist_ok=False)
    with (output / "protocol.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "input": identity,
                "split": split,
                "method": "caption BM25 candidate order",
                "caveat": "same-paper top-five candidates, not multimodal recall",
            },
            stream,
            indent=2,
        )
    summary = summarize(measured)
    write_results(output / "results", measured, summary)
    return summary


def read_verified_rows(path: Path) -> list[dict]:
    result_path = path / "results" / "per-query.jsonl"
    summary = json.loads((path / "results" / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines() if line]
    for row in rows:
        source = {
            "question_id": row["question_id"],
            "paper_id": row["paper_id"],
            "reference": row["reference"],
            "candidates": [{"figure": figure} for figure in row["candidate_ids"]],
        }
        if measure(source, row["scores"]) != row:
            raise ValueError("逐题分数与排名、标注指标不一致")
    actual = summarize(rows)
    if any(summary[key] != value for key, value in actual.items()):
        raise ValueError("汇总指标与逐题结果不一致")
    return rows


def compare(before: Path, after: Path, output: Path, *, samples: int = 2000) -> dict:
    first_protocol, second_protocol = (
        json.loads((item / "protocol.json").read_text(encoding="utf-8")) for item in (before, after)
    )
    if first_protocol["split"] != second_protocol["split"]:
        raise ValueError("不能比较不同数据划分")
    identity_keys = ("plan_sha256", "protocol_sha256", "image_manifest_sha256")
    if any(first_protocol["input"][key] != second_protocol["input"][key] for key in identity_keys):
        raise ValueError("两种方法的固定实验计划或图像清单不一致")
    first, second = read_verified_rows(before), read_verified_rows(after)
    result = {
        "split": first_protocol["split"],
        "before": str(before.resolve()),
        "after": str(after.resolve()),
        "before_per_query_sha256": sha256_file(before / "results" / "per-query.jsonl"),
        "after_per_query_sha256": sha256_file(after / "results" / "per-query.jsonl"),
        "before_summary": summarize(first),
        "after_summary": summarize(second),
        "paired_paper_bootstrap": {
            metric: paired_paper_bootstrap(first, second, metric=metric, samples=samples)
            for metric in ("hit_at_1", "mrr_at_5", "ndcg_at_5")
        },
        "limitations": [
            "单篇论文、固定五个图表候选，只评价一个未穷举标注的参考图表。",
            "候选来自图注 BM25；仅图像重排实验仍受图注召回影响。",
        ],
    }
    output.mkdir(parents=True, exist_ok=False)
    with (output / "comparison.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    baseline = actions.add_parser("baseline")
    for name in ("study", "qasper", "output"):
        baseline.add_argument(f"--{name}", type=Path, required=True)
    baseline.add_argument("--split", choices=("val", "test"), required=True)
    comparison = actions.add_parser("compare")
    for name in ("before", "after", "output"):
        comparison.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    result = (
        caption_bm25_baseline(args.study, args.qasper, args.split, args.output)
        if args.action == "baseline"
        else compare(args.before, args.after, args.output)
    )
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
