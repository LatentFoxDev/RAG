"""Freeze a previously examined ViDoRe page-candidate set for exploratory transfer checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .spiqa_study_data import sha256_file

REVISION = "d5cc75883d92e294f0c0fc2662551c9708a06ebc"
VISUAL_TYPES = {"Chart", "Image", "Infographic", "Table"}


def prepare(dataset: Path, baseline: Path, output: Path) -> dict:
    import pyarrow.parquet as pq

    candidates = [json.loads(line) for line in baseline.read_text(encoding="utf-8").splitlines() if line]
    selected = [row for row in candidates if VISUAL_TYPES & set(row["content_types"])]
    if not selected or len({row["query_id"] for row in selected}) != len(selected):
        raise ValueError("ViDoRe 视觉问题为空或存在重复")
    needed = {str(page) for row in selected for page in row["rankings_top10"]["hybrid"][:5]}
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    pages, checksums = {}, {}
    for file in sorted((dataset / "corpus").glob("*.parquet")):
        parquet = pq.ParquetFile(file)
        for batch in parquet.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                page_id = str(row["corpus_id"])
                if page_id not in needed:
                    continue
                if page_id in pages:
                    raise ValueError("ViDoRe 页 ID 重复")
                raw = row["image"]["bytes"]
                if not isinstance(raw, bytes) or not raw:
                    raise ValueError("ViDoRe 页面图片缺失")
                relative = "images/" + hashlib.sha256(page_id.encode("utf-8")).hexdigest() + ".img"
                (output / relative).write_bytes(raw)
                checksums[relative] = hashlib.sha256(raw).hexdigest()
                pages[page_id] = {
                    "id": page_id,
                    "document_id": row["doc_id"],
                    "page_number": row["page_number_in_doc"] + 1,
                    "text": (row["markdown"] or "")[:4000],
                    "image": relative,
                }
    if set(pages) != needed:
        raise ValueError("ViDoRe 固定候选缺少页面")
    plan = [
        {
            "query_id": row["query_id"],
            "query": row["query"],
            "gold": row["gold"],
            "content_types": row["content_types"],
            "candidates": [pages[str(page)] for page in row["rankings_top10"]["hybrid"][:5]],
        }
        for row in selected
    ]
    files = sorted(dataset.glob("*/*.parquet"))
    if len(files) != 5:
        raise ValueError("ViDoRe 原始文件不完整")
    protocol = {
        "dataset": f"vidore/vidore_v3_computer_science@{REVISION}",
        "source_sha256": {
            str(file.relative_to(dataset)).replace("\\", "/"): sha256_file(file) for file in files
        },
        "prior_baseline_sha256": sha256_file(baseline),
        "candidate_source": "previously saved BM25 + SigLIP RRF top five; not the current ColSmol retriever",
        "sampling": "all queries with at least one visual content type in the prior English results",
        "queries": len(plan),
        "unique_pages": len(pages),
        "documents": len({page["document_id"] for page in pages.values()}),
        "labels": "graded but incomplete; unjudged pages treated as zero for the ranking metrics",
        "scope": "previously examined test set; exploratory page transfer, not independent final test",
        "inputs": "dataset page image and first 4000 characters of dataset markdown; not PDF parsing",
    }
    for filename, value in (
        ("plan.json", plan),
        ("protocol.json", protocol),
        ("image_sha256.json", checksums),
    ):
        (output / filename).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "baseline", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.baseline, args.output), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
