"""Freeze a small, leakage-audited SPIQA figure-retrieval study and fetch its images."""

from __future__ import annotations

import argparse
import hashlib
import json
import secrets
import shutil
import threading
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from research_agent.learning.qasper_domain_data import canonical_paper, stable_int, text_key
from research_agent.learning.spiqa_ranges import (
    ARCHIVE_SHA256,
    ARCHIVE_SIZE,
    MAX_MEMBER_BYTES,
    REVISION,
    fetch_member,
    remote_index,
    zip_member_name,
)
from research_agent.retrieval import LexicalSnapshot

SEED = "spiqa-20261102-v1"
TRAIN_PAPERS = 240
TRAIN_QUESTIONS_PER_PAPER = 2
EVAL_PAPERS = 100
CANDIDATE_COUNT = 5


def ranked_figures(paper: str, figures: dict, question: str) -> list[str]:
    names = sorted(figures)
    records = [
        {
            "id": name,
            "document_id": paper,
            "title": "",
            "text": (figures[name].get("caption") or "").strip() or "emptycaption",
            "locator": name,
        }
        for name in names
    ]
    scores, _ = LexicalSnapshot(records).feature_rows(question, records)
    return [names[index] for index in sorted(range(len(names)), key=lambda i: (-float(scores[i]), names[i]))]


def eligible_questions(paper: str, value: dict) -> list[dict]:
    figures = value["all_figures"]
    if len(figures) < 2:
        return []
    rows = []
    for item in value["qa"]:
        question, reference = item.get("question"), item.get("reference")
        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(reference, str)
            or reference not in figures
        ):
            continue
        names = ranked_figures(paper, figures, question)
        if not any(name != reference for name in names):
            continue
        qid = hashlib.sha256(f"{paper}\0{question}\0{reference}".encode("utf-8")).hexdigest()
        rows.append(
            {
                "question_id": qid,
                "paper_id": paper,
                "question": question,
                "reference": reference,
                "ranked": names,
            }
        )
    unique = {row["question_id"]: row for row in rows}
    return sorted(unique.values(), key=lambda row: stable_int(SEED, row["question_id"]))


def pick_papers(
    data: dict, protected: set[str], count: int, per_paper: int, exclude_questions: set[str]
) -> list[dict]:
    ordered = sorted(data, key=lambda paper: stable_int(SEED, paper))
    chosen, papers = [], set()
    for paper in ordered:
        canonical = canonical_paper(paper)
        if canonical in protected or canonical in papers:
            continue
        usable = [
            row
            for row in eligible_questions(paper, data[paper])
            if text_key(row["question"]) not in exclude_questions
        ]
        if len(usable) < per_paper:
            continue
        chosen.extend(usable[:per_paper])
        papers.add(canonical)
        if len(papers) == count:
            break
    if len(papers) != count:
        raise ValueError(f"符合要求的独立论文数量不足：{len(papers)}/{count}")
    return chosen


def make_plan(metadata: Path, qasper: Path, *, train_papers: int | None = None) -> tuple[dict, dict]:
    if train_papers is None:
        train_papers = TRAIN_PAPERS
    if type(train_papers) is not int or train_papers < 2 or train_papers % 2:
        raise ValueError("训练论文数须为不小于 2 的偶数，以确保四卡梯度累积不丢弃样本")

    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))

    datasets = {
        "train": load(metadata / "train_val/SPIQA_train.json"),
        "val": load(metadata / "train_val/SPIQA_val.json"),
        "test": load(metadata / "test-A/SPIQA_testA.json"),
    }
    qasper_ids = {
        split: {canonical_paper(paper) for paper in load(qasper / f"qasper-{split}-v0.3.json")}
        for split in ("train", "dev", "test")
    }
    all_qasper = set().union(*qasper_ids.values())
    eval_ids = {canonical_paper(paper) for name in ("val", "test") for paper in datasets[name]}
    rows = {
        split: pick_papers(datasets[split], all_qasper, EVAL_PAPERS, 1, set()) for split in ("val", "test")
    }
    evaluation_questions = {text_key(row["question"]) for name in ("val", "test") for row in rows[name]}
    protected_train = qasper_ids["dev"] | qasper_ids["test"] | eval_ids
    rows["train"] = pick_papers(
        datasets["train"], protected_train, train_papers, TRAIN_QUESTIONS_PER_PAPER, evaluation_questions
    )
    actual_papers = {
        split: {canonical_paper(row["paper_id"]) for row in data} for split, data in rows.items()
    }
    if any(
        actual_papers[a] & actual_papers[b] for a, b in (("train", "val"), ("train", "test"), ("val", "test"))
    ):
        raise ValueError("SPIQA 论文出现在不同划分中")
    result = {}
    for split, values in rows.items():
        result[split] = []
        for row in values:
            paper, reference, ordered = row["paper_id"], row["reference"], row["ranked"]
            figure_map = datasets[split][paper]["all_figures"]
            names = (
                [reference, next(name for name in ordered if name != reference)]
                if split == "train"
                else ordered[:CANDIDATE_COUNT]
            )
            prefix = "SPIQA_testA_Images" if split == "test" else "SPIQA_train_val_Images"
            candidates = []
            for name in names:
                member = zip_member_name(paper, name, prefix=prefix)
                candidates.append(
                    {
                        "figure": name,
                        "caption": figure_map[name].get("caption") or "",
                        "content_type": figure_map[name].get("content_type") or "unknown",
                        "figure_type": figure_map[name].get("figure_type") or "unknown",
                        "member": member,
                        "image": f"images/{member}",
                    }
                )
            result[split].append(
                {
                    "question_id": row["question_id"],
                    "paper_id": paper,
                    "question": row["question"],
                    "reference": reference,
                    "candidates": candidates,
                }
            )
    protocol = {
        "dataset": f"google/spiqa@{REVISION}",
        "seed": SEED,
        "train_archive_expected_size": ARCHIVE_SIZE,
        "train_archive_official_lfs_sha256": ARCHIVE_SHA256,
        "source_integrity": "official pinned metadata; selective HTTP ranges and ZIP member CRC checked, full archive SHA-256 not verified",
        "sampling": {
            "train_papers": train_papers,
            "questions_per_train_paper": TRAIN_QUESTIONS_PER_PAPER,
            "val_papers": EVAL_PAPERS,
            "testA_papers": EVAL_PAPERS,
            "eval_max_candidates": CANDIDATE_COUNT,
        },
        "candidate_selection": "all figures in same paper ranked by caption BM25, retain top 5; no gold injection",
        "train_pair": "annotated reference vs highest-ranked other figure in same paper (unjudged weak negative)",
        "split_audit": "remove arXiv version suffix; train excludes QASPER dev/test and SPIQA val/testA; val/testA exclude all QASPER papers",
        "unit": "figure/table crop with caption, not a full PDF page",
        "labels": "single dataset reference; other figures may also answer and are not proven irrelevant",
        "questions": {name: len(values) for name, values in result.items()},
        "candidate_hit": {
            name: sum(row["reference"] in {c["figure"] for c in row["candidates"]} for row in result[name])
            for name in ("val", "test")
        },
    }
    return result, protocol


def download_assets(
    root: Path, metadata: Path, rows: dict, workers: int, reuse_root: Path | None = None
) -> dict:
    needed = {}
    for values in rows.values():
        for row in values:
            for item in row["candidates"]:
                previous = needed.setdefault(item["member"], item["image"])
                if previous != item["image"]:
                    raise ValueError("同一图片路径不一致")
    if reuse_root is not None:
        reuse_root = reuse_root.resolve(strict=True)
        identity = json.loads((reuse_root / ".research-agent-spiqa-subset.json").read_text(encoding="utf-8"))
        if identity.get("dataset_revision") != REVISION:
            raise ValueError("复用图片来自不同 SPIQA 版本")
        previous_hashes = json.loads((reuse_root / "image_sha256.json").read_text(encoding="utf-8"))
        for relative in sorted(set(needed.values()) & set(previous_hashes)):
            source = (reuse_root / relative).resolve(strict=True)
            target = root / relative
            if not source.is_relative_to(reuse_root / "images") or not target.resolve().is_relative_to(
                root / "images"
            ):
                raise ValueError("图片路径不在实验目录内")
            if hashlib.sha256(source.read_bytes()).hexdigest() != previous_hashes[relative]:
                raise ValueError("复用的原图片哈希不一致")
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
    local = threading.local()
    with requests.Session() as session:
        index = remote_index(session)
    test_zip = metadata / "test-A/SPIQA_testA_Images.zip"
    with zipfile.ZipFile(test_zip) as archive:
        test_index = {item.filename: item for item in archive.infolist()}
        if len(test_index) != len(archive.infolist()):
            raise ValueError("SPIQA test-A ZIP 存在重复条目")
        test_needed = {name: path for name, path in needed.items() if name.startswith("SPIQA_testA_Images/")}
        for name, relative in test_needed.items():
            if name not in test_index:
                raise ValueError(f"test-A 缺少指定图片：{name}")
            if not 0 < test_index[name].file_size <= MAX_MEMBER_BYTES:
                raise ValueError("test-A 图片大小不受支持")
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            raw = archive.read(test_index[name])
            with Image.open(BytesIO(raw)) as image:
                if image.format != "PNG" or image.width * image.height > 20_000_000:
                    raise ValueError("test-A 图片类型或尺寸不受支持")
                image.verify()
            if target.exists() and target.read_bytes() != raw:
                raise ValueError("已有 test-A 图片内容不一致")
            if not target.exists():
                temp = target.with_name(target.name + ".download-" + secrets.token_hex(4))
                with temp.open("xb") as output:
                    output.write(raw)
                temp.rename(target)
    remote_needed = {
        name: path for name, path in needed.items() if name.startswith("SPIQA_train_val_Images/")
    }
    if set(remote_needed) - set(index):
        raise ValueError(f"train/val ZIP 缺少 {len(set(remote_needed) - set(index))} 张指定图片")

    def fetch(item):
        name, relative = item
        info = index[name]
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            raw = target.read_bytes()
            if len(raw) != info.file_size or zlib.crc32(raw) & 0xFFFFFFFF != info.CRC:
                raise ValueError("已有图片未通过原始 ZIP CRC 校验")
        else:
            if not hasattr(local, "session"):
                local.session = requests.Session()
            raw = fetch_member(local.session, info)
            temp = target.with_name(target.name + ".download-" + secrets.token_hex(4))
            with temp.open("xb") as output:
                output.write(raw)
            temp.rename(target)
        with Image.open(BytesIO(raw)) as image:
            if image.format != "PNG" or image.width * image.height > 20_000_000:
                raise ValueError("图片类型或尺寸不受支持")
            image.verify()
        return relative, hashlib.sha256(raw).hexdigest()

    checksums = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(fetch, item) for item in sorted(remote_needed.items())]
        for number, future in enumerate(as_completed(futures), 1):
            relative, digest = future.result()
            checksums[relative] = digest
            if number % 100 == 0 or number == len(futures):
                print(f"已校验 train/val 图片 {number}/{len(futures)}", flush=True)
    for relative in test_needed.values():
        checksums[relative] = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    return checksums


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "qasper", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 25))
    parser.add_argument("--train-papers", type=int, default=TRAIN_PAPERS)
    parser.add_argument("--reuse-images-from", type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    marker = root / ".research-agent-spiqa-subset.json"
    identity = {"dataset_revision": REVISION, "seed": SEED}
    if args.train_papers != TRAIN_PAPERS:
        identity["train_papers"] = args.train_papers
    if root.exists():
        if not args.resume or not marker.is_file():
            raise SystemExit("输出目录已存在且不是续传任务，不会覆盖。")
        if json.loads(marker.read_text(encoding="utf-8")) != identity:
            raise SystemExit("输出目录属于其他实验，不会覆盖。")
    else:
        root.mkdir(parents=True, exist_ok=False)
        marker.write_text(json.dumps(identity), encoding="utf-8")
    plan_path, protocol_path = root / "plan.json", root / "protocol.json"
    rows, protocol = make_plan(args.metadata, args.qasper, train_papers=args.train_papers)
    if plan_path.exists() or protocol_path.exists():
        if not args.resume or not plan_path.is_file() or not protocol_path.is_file():
            raise SystemExit("实验计划不完整或未指定续传，不会覆盖。")
        if (
            json.loads(plan_path.read_text(encoding="utf-8")) != rows
            or json.loads(protocol_path.read_text(encoding="utf-8")) != protocol
        ):
            raise SystemExit("现有实验计划与数据或配置不一致，不会覆盖。")
    else:
        plan_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(protocol, ensure_ascii=False), flush=True)
    checksums = download_assets(root, args.metadata, rows, args.workers, reuse_root=args.reuse_images_from)
    checksum_path = root / "image_sha256.json"
    if checksum_path.exists():
        if json.loads(checksum_path.read_text(encoding="utf-8")) != checksums:
            raise ValueError("已有图片校验清单不一致")
    else:
        checksum_path.write_text(
            json.dumps(checksums, ensure_ascii=False, sort_keys=True, indent=2), encoding="utf-8"
        )
    print(f"SPIQA 子集准备完成：{len(checksums)} 张图片", flush=True)


if __name__ == "__main__":
    main()
