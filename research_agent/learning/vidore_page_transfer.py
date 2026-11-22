"""Compare Qwen rerankers on frozen ViDoRe page candidates; exploratory only."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

from .distributed_study import barrier, setup_cuda, shutdown
from .spiqa_model import MAX_LENGTH, MAX_PIXELS, MIN_PIXELS, load_model, preprocess_pair
from .spiqa_study_data import sha256_file


def load_plan(root: Path, *, verify_images: bool):
    root = root.resolve(strict=True)
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    rows = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    checksums = json.loads((root / "image_sha256.json").read_text(encoding="utf-8"))
    if len(rows) != protocol["queries"] or len({row["query_id"] for row in rows}) != len(rows):
        raise ValueError("ViDoRe 固定问题数量不一致")
    used = set()
    for row in rows:
        ids = [page["id"] for page in row["candidates"]]
        if len(ids) != 5 or len(set(ids)) != 5 or not row["gold"]:
            raise ValueError("ViDoRe 固定候选或标签不完整")
        for page in row["candidates"]:
            image = (root / page["image"]).resolve(strict=True)
            if not image.is_relative_to(root / "images") or page["image"] not in checksums:
                raise ValueError("ViDoRe 图片路径无效")
            used.add(page["image"])
    if used != set(checksums) or len(used) != protocol["unique_pages"]:
        raise ValueError("ViDoRe 图片清单不一致")
    if verify_images:
        for image in used:
            if sha256_file(root / image) != checksums[image]:
                raise ValueError("ViDoRe 图片哈希校验失败")
    return rows, {
        "plan_sha256": sha256_file(root / "plan.json"),
        "protocol_sha256": sha256_file(root / "protocol.json"),
        "image_manifest_sha256": sha256_file(root / "image_sha256.json"),
    }


def measure(row: dict, scores: list[float]) -> dict:
    pages = row["candidates"]
    if len(scores) != len(pages) or any(not math.isfinite(score) for score in scores):
        raise ValueError("页面重排分数无效")
    ordered = sorted(range(len(pages)), key=lambda i: (-scores[i], i))
    ranking = [pages[i]["id"] for i in ordered]
    gold = row["gold"]
    grades = [int(gold.get(page, 0)) for page in ranking]
    ideal = sorted((int(value) for value in gold.values()), reverse=True)[:5]
    dcg = sum((2**value - 1) / math.log2(i + 2) for i, value in enumerate(grades))
    idcg = sum((2**value - 1) / math.log2(i + 2) for i, value in enumerate(ideal))
    return {
        "query_id": row["query_id"],
        "candidate_ids": [page["id"] for page in pages],
        "candidate_documents": [page["document_id"] for page in pages],
        "gold": gold,
        "scores": scores,
        "ranking": ranking,
        "hit_at_1": int(grades[0] > 0),
        "ndcg_at_5": dcg / idcg if idcg else 0.0,
        "recall_at_5": sum(grade > 0 for grade in grades) / len(gold),
    }


def summarize(rows: list[dict]) -> dict:
    return {
        "queries": len(rows),
        **{
            name: sum(row[name] for row in rows) / len(rows)
            for name in ("hit_at_1", "ndcg_at_5", "recall_at_5")
        },
    }


def write_run(output: Path, protocol: dict, rows: list[dict], elapsed: float) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    (output / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (output / "per-query.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    result = {
        **summarize(rows),
        "seconds": round(elapsed, 3),
        "per_query_sha256": sha256_file(output / "per-query.jsonl"),
    }
    (output / "summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def run(args):
    if args.action == "baseline":
        rows, identity = load_plan(args.study, verify_images=True)
        measured = [measure(row, [-float(i) for i in range(5)]) for row in rows]
        print(
            json.dumps(
                write_run(
                    args.output, {"input": identity, "method": "historical BM25 + SigLIP RRF"}, measured, 0.0
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    import torch
    import torch.distributed as dist
    from PIL import Image

    rank, world, local = setup_cuda()
    if rank == 0:
        _, identity = load_plan(args.study, verify_images=True)
        print(json.dumps({"verified_input": identity}), flush=True)
    barrier()
    rows, identity = load_plan(args.study, verify_images=False)
    if args.output.exists():
        raise ValueError("页面评估输出已存在，拒绝覆盖")
    device = f"cuda:{local}"
    started = time.perf_counter()
    model = load_model(args.model, device, quantized=False, adapter=args.adapter)
    local_results = []
    with torch.inference_mode():
        for index in range(rank, len(rows), world):
            row = rows[index]
            scores = []
            for page in row["candidates"]:
                with Image.open(args.study / page["image"]) as img:
                    document = {"text": page["text"].strip() or "[no text]", "image": img.convert("RGB")}
                features = preprocess_pair(model, row["query"], document, device)
                scores.append(float(model(features)["scores"].float().view(-1).item()))
            local_results.append(measure(row, scores))
    gathered = [None] * world
    if dist.is_initialized():
        dist.all_gather_object(gathered, local_results)
    else:
        gathered = [local_results]
    flattened = [item for group in gathered for item in group]
    result = {item["query_id"]: item for item in flattened}
    if len(result) != len(flattened) or set(result) != {row["query_id"] for row in rows}:
        raise ValueError("分布式页面评测问题不完整")
    if rank == 0:
        protocol = {
            "input": identity,
            "model": str(args.model.resolve()),
            "adapter": str(args.adapter.resolve()) if args.adapter else None,
            "adapter_sha256": sha256_file(args.adapter / "adapter_model.safetensors")
            if args.adapter
            else None,
            "precision": "bf16",
            "max_length": MAX_LENGTH,
            "image_min_pixels": MIN_PIXELS,
            "image_max_pixels": MAX_PIXELS,
            "workers": world,
            "limitation": "previously examined test; two documents; sparse relevance labels",
        }
        report = write_run(
            args.output, protocol, [result[row["query_id"]] for row in rows], time.perf_counter() - started
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)
    barrier()
    shutdown()


def compare(before: Path, after: Path, output: Path) -> dict:
    def read(path):
        protocol = json.loads((path / "protocol.json").read_text(encoding="utf-8"))
        summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
        source = path / "per-query.jsonl"
        if summary["per_query_sha256"] != sha256_file(source):
            raise ValueError("页面评测逐题结果哈希不一致")
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
        for row in rows:
            candidates = [
                {"id": page, "document_id": document}
                for page, document in zip(row["candidate_ids"], row["candidate_documents"], strict=True)
            ]
            source_row = {"query_id": row["query_id"], "gold": row["gold"], "candidates": candidates}
            if measure(source_row, row["scores"]) != row:
                raise ValueError("页面逐题评分与排名不一致")
        if (
            not rows
            or len({row["query_id"] for row in rows}) != len(rows)
            or any(summary[key] != value for key, value in summarize(rows).items())
        ):
            raise ValueError("页面评测汇总或问题集合不一致")
        return protocol, {row["query_id"]: row for row in rows}

    left_protocol, left = read(before)
    right_protocol, right = read(after)
    if left_protocol["input"] != right_protocol["input"] or set(left) != set(right) or not left:
        raise ValueError("页面评测问题集合不同")
    for qid in left:
        if any(left[qid][key] != right[qid][key] for key in ("candidate_ids", "candidate_documents", "gold")):
            raise ValueError("页面评测候选或标签不一致")
    result = {
        "before": summarize(list(left.values())),
        "after": summarize(list(right.values())),
        "delta": {
            key: sum(right[qid][key] - left[qid][key] for qid in left) / len(left)
            for key in ("hit_at_1", "ndcg_at_5", "recall_at_5")
        },
        "limitation": "仅 2 份文档且测试集此前已检查，不报告独立样本置信区间。",
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("baseline", "evaluate"):
        item = sub.add_parser(action)
        item.add_argument("--study", required=True, type=Path)
        item.add_argument("--output", required=True, type=Path)
        if action == "evaluate":
            item.add_argument("--model", required=True, type=Path)
            item.add_argument("--adapter", type=Path)
    item = sub.add_parser("compare")
    for name in ("before", "after", "output"):
        item.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        print(json.dumps(compare(args.before, args.after, args.output), ensure_ascii=False), flush=True)
    else:
        run(args)


if __name__ == "__main__":
    main()
