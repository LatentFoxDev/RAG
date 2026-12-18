"""Expand replay coverage while matching the baseline task and image counts."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from research_agent.llm import structured_prompt
from research_agent.schemas import VisualAnswerOutput, VisualAnswerReviewOutput
from research_agent.visual_answer import ANSWER_TASK, REVIEW_TASK
from scripts.prepare_local_vlm_data import digest, jsonl, stable_key, write_split

TASKS = {"answer": (ANSWER_TASK, VisualAnswerOutput), "review": (REVIEW_TASK, VisualAnswerReviewOutput)}


def category(row):
    target = row["target"]
    status = target.get("status") or target["verdicts"][0]["status"]
    return row["task"], status, bool(row["images"])


def pick_unused(rows, count, earlier_papers):
    by_paper = defaultdict(list)
    for row in sorted(rows, key=lambda x: (x["paper_id"] in earlier_papers, stable_key(x["id"]))):
        by_paper[row["paper_id"]].append(row)
    spread = (row for group in zip_longest(*by_paper.values()) for row in group if row is not None)
    return [row for _, row in zip(range(count), spread, strict=False)]


def resize_assets(row, output, images_root, max_edge, folder="pages-broad"):
    sources = {source["source_id"]: source for source in row["payload"]["sources"]}
    for source_id, relative in row["images"].items():
        original = (images_root / relative).resolve(strict=True)
        if not original.is_relative_to(images_root):
            raise ValueError(f"A training image is outside the frozen data: {row['id']}")
        source = sources[source_id]
        original_sha = source["image_sha256"]
        if digest(original.read_bytes()) != original_sha:
            raise ValueError(f"Training image fingerprint changed: {row['id']}")
        relative = f"{folder}/{original_sha}.jpg"
        destination = output / relative
        if not destination.exists():
            with Image.open(original) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                rgb.save(destination, format="JPEG", quality=82, optimize=True)
        row["images"][source_id] = relative
        source["image_sha256"] = digest(destination.read_bytes())
        source["original_image_sha256"] = original_sha


def build_replay(args):
    prior = list(jsonl(args.prior))
    prior_ids = {row["id"] for row in prior}
    prior_papers = {row["paper_id"] for row in prior}
    excluded = {row["paper_id"] for path in args.exclude for row in jsonl(path)}
    unused = defaultdict(list)
    for row in jsonl(args.train):
        if row["paper_id"] in excluded:
            raise ValueError("An original training paper is in an evaluation split")
        if row["id"] in prior_ids:
            continue
        task, schema = TASKS[row["task"]]
        system, text = structured_prompt(task, row["payload"], schema, profile="concise")
        if len(system) + len(text) <= 9700:
            unused[category(row)].append(row)
    groups = defaultdict(list)
    for row in prior:
        groups[category(row)].append(row)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "pages-broad").mkdir()
    images_root = args.train.parent.resolve()
    added, control, fresh = [], [], []
    for key, old in sorted(groups.items()):
        new = pick_unused(unused[key], len(old), prior_papers)
        for row in new:
            resize_assets(row, args.out, images_root, args.max_edge)
        fresh.extend(new)
        replay = [{**row, "id": row["id"] + ":budget-replay"} for row in old]
        control.extend(replay)
        added.extend([*new, *replay[: len(old) - len(new)]])
    if not fresh or prior_papers & excluded or {row["paper_id"] for row in added} & excluded:
        raise ValueError("Invalid paper split or no added coverage")
    if Counter(map(category, control)) != Counter(map(category, added)):
        raise ValueError("Replay group counts differ")
    if len({row["id"] for row in added} | prior_ids) != len(prior) + len(added):
        raise ValueError("A new or repeated row ID is ambiguous")
    paths = {"control": args.out / "replay-control.jsonl", "broad": args.out / "replay-broad.jsonl"}
    for arm, rows in (("control", control), ("broad", added)):
        write_split(paths[arm], sorted(rows, key=lambda row: stable_key(row["id"])))
    receipt = {
        "baseline_rows": len(prior),
        "additional_per_arm": len(added),
        "new_unique_rows": len(fresh),
        "new_papers": len({row["paper_id"] for row in fresh} - prior_papers),
        "new_images": len(list((args.out / "pages-broad").iterdir())),
        "prior_sha256": digest(args.prior.read_bytes()),
        "base_sha256": digest(args.train.read_bytes()),
        "additional_sha256": {name: digest(path.read_bytes()) for name, path in paths.items()},
        "group_counts": {"/".join(map(str, key)): len(rows) for key, rows in sorted(groups.items())},
        "new_group_counts": {
            "/".join(map(str, key)): count for key, count in sorted(Counter(map(category, fresh)).items())
        },
    }
    manifest = args.out / "breadth-manifest.json"
    manifest.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    archive_path = args.out / "broad-replay-v13.zip"
    with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in (*paths.values(), manifest, *(args.out / "pages-broad").iterdir()):
            archive.write(path, path.relative_to(args.out).as_posix())
    with archive_path.open("rb") as file:
        archive_sha = hashlib.file_digest(file, "sha256").hexdigest()
    print(
        json.dumps({**receipt, "archive_sha256": archive_sha, "bytes": archive_path.stat().st_size}, indent=2)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-edge", type=int, default=448)
    build_replay(parser.parse_args())


if __name__ == "__main__":
    main()
