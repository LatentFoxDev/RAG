"""冻结离线生成模型的样本、证据编号与本地页图。"""

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from research_agent.schemas import VisualAnswerReviewOutput
from scripts.local_vlm_passages import PASSAGE_ID, PassageAnswer, answer_labels, expand_answer, make_input
from scripts.prepare_local_vlm_data import jsonl, paper_key, validate_answer


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_image(path, source, output):
    resolved = path.resolve(strict=True)
    if source["image_sha256"] != sha(resolved):
        raise ValueError(f"{path.name} 与样本的图像指纹不一致")
    with resolved.open("rb") as stream:
        head = stream.read(8)
    extension = "png" if head == b"\x89PNG\r\n\x1a\n" else "jpg" if head[:3] == b"\xff\xd8\xff" else ""
    if not extension:
        raise ValueError("页图格式无效")
    relative = f"assets/{source['image_sha256']}.{extension}"
    target = output / relative
    if not target.exists():
        try:
            os.link(resolved, target)
        except OSError:
            shutil.copyfile(resolved, target)
    if sha(target) != source["image_sha256"]:
        raise ValueError("打包后的图像不一致")
    return relative


def freeze(args):
    excluded = {paper_key(row["paper_id"]) for path in args.exclude for row in jsonl(path)}
    quarantine = tuple(
        entry["source_row_prefix"]
        for path in args.quarantine
        for entry in json.loads(path.read_bytes())["excluded_from_later_training"]
    )
    quarantined = []
    roots = [path.resolve(strict=True) for path in args.inputs]
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "assets").mkdir()
    kept, types, skipped, seen, papers, used = 0, Counter(), [], set(), set(), set()
    paths = {}
    with (out / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as dest:
        for path in roots:
            raw_root = path.parent
            for row in jsonl(path):
                sid = row["id"]
                paper = paper_key(row["paper_id"])
                if paper in excluded or sid in seen:
                    raise ValueError(f"{sid} 的论文划分或编号冲突")
                seen.add(sid)
                parent = row.get("provenance", {}).get("parallel_source_id", sid)
                if not args.evaluation and (sid.startswith(quarantine) or parent.startswith(quarantine)):
                    quarantined.append(sid)
                    continue
                sources = row["payload"]["sources"]
                if args.omit_named_page_check:
                    row["payload"].pop("named_page_check", None)
                if args.omit_chart_measurements:
                    for source in sources:
                        source.pop("pdf_vector_charts", None)
                if args.omit_table_cells:
                    for source in sources:
                        source.pop("pdf_tables", None)
                data, bindings = make_input(row["payload"], row["images"])
                if row["task"] == "answer":
                    label = answer_labels(row["target"], sources, bindings)
                    if label is not None:
                        expanded = expand_answer(PassageAnswer.model_validate(label), sources, bindings)
                        if not validate_answer(expanded.model_dump(), sources, list(row["images"].items())):
                            raise ValueError(f"{sid} 训练标签未通过引用绑定")
                elif row["task"] == "review":
                    label = VisualAnswerReviewOutput.model_validate(row["target"]).model_dump()
                else:
                    raise ValueError("格式只接受生成或复核任务")
                if label is None and not args.evaluation:
                    skipped.append(sid)
                    continue
                assets = {}
                for source in sources:
                    source_id = source["source_id"]
                    if source_id not in row["images"]:
                        continue
                    relative = Path(row["images"][source_id])
                    candidate = (raw_root / relative).resolve()
                    if not candidate.is_relative_to(raw_root):
                        raise ValueError("图像超出原始样本目录")
                    key = candidate, source["image_sha256"]
                    if key not in paths:
                        paths[key] = check_image(candidate, source, out)
                    assets[source_id] = paths[key]
                    used.add(assets[source_id])
                row["images"] = assets
                row["evidence_packet"] = {
                    "format": PASSAGE_ID,
                    "input": data,
                    "bindings": bindings,
                    "target": label,
                }
                dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                papers.add(paper)
                types[f"{row['task']}/{'有图' if assets else '纯文字'}"] += 1
                kept += 1
    if not kept:
        raise ValueError("本次没有冻结任何可用样本")
    manifest = {
        "format": PASSAGE_ID,
        "purpose": "evaluation" if args.evaluation else "train",
        "input_sha256": [sha(path) for path in roots],
        "exclusion_sha256": [sha(path) for path in args.exclude],
        "sample_sha256": sha(out / "samples.jsonl"),
        "rows": kept,
        "papers": len(papers),
        "unique_images": len(used),
        "categories": types,
        "unrepresentable_train_ids": skipped,
        "quarantine_sha256": [sha(path) for path in args.quarantine],
        "quarantined_train_ids": quarantined,
        "omit_chart_measurements": args.omit_chart_measurements,
        "omit_table_cells": args.omit_table_cells,
        "omit_named_page_check": args.omit_named_page_check,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k != "unrepresentable_train_ids"}, ensure_ascii=False
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--quarantine", type=Path, action="append", default=[])
    parser.add_argument("--omit-chart-measurements", action="store_true")
    parser.add_argument("--omit-table-cells", action="store_true")
    parser.add_argument("--omit-named-page-check", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evaluation", action="store_true")
    freeze(parser.parse_args())


if __name__ == "__main__":
    main()
