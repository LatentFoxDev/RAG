"""Validate the immutable SPIQA study plan and its locally stored image assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .qasper_domain_data import canonical_paper
from .spiqa_ranges import REVISION


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_study(root: Path, qasper: Path, *, verify_images: bool = True) -> tuple[dict, dict]:
    root = root.resolve(strict=True)
    rows = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    checksums = json.loads((root / "image_sha256.json").read_text(encoding="utf-8"))
    if protocol["dataset"] != f"google/spiqa@{REVISION}" or set(rows) != {"train", "val", "test"}:
        raise ValueError("未知的 SPIQA 实验版本或划分")
    qasper_sets = {
        split: {
            canonical_paper(paper)
            for paper in json.loads((qasper / f"qasper-{split}-v0.3.json").read_text(encoding="utf-8"))
        }
        for split in ("train", "dev", "test")
    }
    papers, ids, used_images = {}, set(), set()
    for split, items in rows.items():
        if len(items) != protocol["questions"][split]:
            raise ValueError("SPIQA 问题数与冻结协议不一致")
        papers[split] = set()
        candidate_hits = 0
        for row in items:
            expected = hashlib.sha256(
                f"{row['paper_id']}\0{row['question']}\0{row['reference']}".encode("utf-8")
            ).hexdigest()
            if row["question_id"] != expected or expected in ids:
                raise ValueError("SPIQA 问题重复或内容发生变化")
            ids.add(expected)
            paper = canonical_paper(row["paper_id"])
            papers[split].add(paper)
            if (
                split == "train"
                and paper in qasper_sets["dev"] | qasper_sets["test"]
                or split != "train"
                and paper in set().union(*qasper_sets.values())
            ):
                raise ValueError("SPIQA 与 QASPER 保护论文重叠")
            candidates = row["candidates"]
            names = [item["figure"] for item in candidates]
            if len(set(names)) != len(names) or len(names) < 1:
                raise ValueError("SPIQA 候选图片重复或为空")
            if split == "train" and (
                len(names) != 2 or names[0] != row["reference"] or names[1] == row["reference"]
            ):
                raise ValueError("SPIQA 训练正负候选不符合协议")
            if split != "train" and len(names) > protocol["sampling"]["eval_max_candidates"]:
                raise ValueError("SPIQA 评估候选超出预设上限")
            candidate_hits += row["reference"] in names
            for item in candidates:
                relative = item["image"]
                path = (root / relative).resolve(strict=True)
                if (
                    not path.is_relative_to(root / "images")
                    or not path.is_file()
                    or relative not in checksums
                ):
                    raise ValueError("SPIQA 图片不在本实验目录或缺少哈希")
                used_images.add(relative)
        if split != "train" and candidate_hits != protocol["candidate_hit"][split]:
            raise ValueError("SPIQA 固定候选覆盖数发生变化")
    if any(papers[a] & papers[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("SPIQA 不同划分之间存在论文重叠")
    if used_images != set(checksums):
        raise ValueError("SPIQA 图片清单与固定候选不一致")
    if verify_images:
        for relative in sorted(used_images):
            if sha256_file(root / relative) != checksums[relative]:
                raise ValueError(f"SPIQA 图片校验失败：{relative}")
    return rows, {
        "plan_sha256": sha256_file(root / "plan.json"),
        "protocol_sha256": sha256_file(root / "protocol.json"),
        "image_manifest_sha256": sha256_file(root / "image_sha256.json"),
        "images": len(used_images),
        "image_hashes_verified": verify_images,
    }
