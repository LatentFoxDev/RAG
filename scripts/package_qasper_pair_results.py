"""Package only completed QASPER paired-study reports, excluding model weights."""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from pathlib import Path

ROOT = Path("/aiarena/gpfs/ResearchAgent-QASPER-TEXT-PAIR-20261102-v1")
OUTPUT = ROOT / "qasper-text-pair-results-20261102-v1.tar.gz"
NAMES = ("random_bce", "random_ranknet", "mixed_bce")


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def package() -> dict:
    sources = [
        ROOT / "runs-v1/frozen-selection.json",
        ROOT / "run-all-paired-studies-v2.log",
        ROOT / "eval-random-bce-epoch2.log",
        ROOT / "runs-v1/eval-random_bce-epoch2",
        ROOT / "runs-v1/compare-random_bce-epoch2-mixed_bce",
        *(ROOT / f"runs-v1/train-{name}/training_report.json" for name in NAMES),
        *(ROOT / f"runs-v1/eval-{name}" for name in NAMES),
        *(ROOT / f"runs-v1/compare-start-{name}" for name in NAMES),
        *(ROOT / f"runs-v1/compare-random_bce-{name}" for name in ("random_ranknet", "mixed_bce")),
        ROOT / "holdout-v1",
        ROOT / "scifact-transfer-v1",
        ROOT / "t2-chinese-transfer-v1",
        ROOT / "data/qasper-scifact-reference-20261102-v1",
        ROOT / "data/qasper-t2-reference-20261102-v1",
    ]
    for name in NAMES:
        for required in (
            ROOT / f"runs-v1/eval-{name}/epoch_verification.json",
            ROOT / f"holdout-v1/compare-start-{name}/comparison.json",
            ROOT / f"scifact-transfer-v1/compare-starting_model-{name}/comparison.json",
            ROOT / f"t2-chinese-transfer-v1/compare-starting_model-{name}/comparison.json",
        ):
            if not required.is_file():
                raise FileNotFoundError(f"实验尚未完成：{required}")
    for name in ("random_ranknet", "mixed_bce"):
        if not (ROOT / f"runs-v1/compare-random_bce-{name}/comparison.json").is_file():
            raise FileNotFoundError(f"缺少开发集匹配比较：{name}")
        for folder in ("scifact-transfer-v1", "t2-chinese-transfer-v1"):
            if not (ROOT / f"{folder}/compare-random_bce-{name}/comparison.json").is_file():
                raise FileNotFoundError(f"缺少外部数据匹配比较：{folder}/{name}")
    if not (ROOT / "runs-v1/compare-random_bce-epoch2-mixed_bce/comparison.json").is_file():
        raise FileNotFoundError("缺少同一训练轮次的负例组比较")
    files = []
    for source in sources:
        if not source.exists() or source.is_symlink():
            raise ValueError(f"输入缺失或是软链接：{source}")
        files.extend(sorted(p for p in source.rglob("*") if p.is_file()) if source.is_dir() else [source])
    manifest = []
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError(f"拒绝包含软链接或目录外的文件：{path}")
        if path.suffix in {".safetensors", ".bin", ".pt", ".pth"}:
            raise ValueError(f"结果包不包含模型权重：{path}")
        manifest.append(
            {"path": path.relative_to(ROOT).as_posix(), "bytes": path.stat().st_size, "sha256": digest(path)}
        )
    payload = json.dumps({"files": manifest}, ensure_ascii=False, indent=2).encode("utf-8")
    with tarfile.open(OUTPUT, mode="x:gz") as archive:
        for path in files:
            archive.add(path, arcname=path.relative_to(ROOT).as_posix(), recursive=False)
        record = tarfile.TarInfo("MANIFEST.json")
        record.size = len(payload)
        archive.addfile(record, io.BytesIO(payload))
    return {
        "archive": str(OUTPUT),
        "files": len(files),
        "bytes": OUTPUT.stat().st_size,
        "sha256": digest(OUTPUT),
    }


if __name__ == "__main__":
    print(json.dumps(package(), ensure_ascii=False))
