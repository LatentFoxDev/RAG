"""python -m research_agent.learning --data labels.jsonl --output runs/first"""

import argparse
import json

from research_agent.learning.train import train_ranker


def main() -> None:
    parser = argparse.ArgumentParser(description="CPU 成对偏好排序训练，输出安全 JSON 权重和基线对照")
    parser.add_argument("--data", required=True, help="UTF-8 JSONL 标注数据")
    parser.add_argument("--output", required=True, help="尚不存在的输出目录")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--c", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--max-pairs-per-query", type=int, default=512)
    args = parser.parse_args()
    try:
        report = train_ranker(
            args.data,
            args.output,
            seed=args.seed,
            k=args.k,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            regularizations=tuple(args.c),
            max_pairs_per_query=args.max_pairs_per_query,
        )
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(2, f"训练失败：{exc}\n")
    print(
        json.dumps(
            {"output": args.output, "test": report["metrics"]["test"], "warnings": report["warnings"]},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
