"""发现研究集论文中具有可复核矢量柱状图的原页。"""

import argparse
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

from scripts.local_vlm_vector_charts import SCHEMA, extract_charts
from scripts.prepare_local_vlm_data import jsonl, paper_key


def scan(item):
    split, path = item
    charts, pages, errors = [], 0, []
    try:
        pdf = path.read_bytes()
        fingerprint = hashlib.sha256(pdf).hexdigest()
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            for number in range(min(len(doc), 60)):
                page = doc[number]
                pages += 1
                try:
                    found = extract_charts(page)
                except (ValueError, TypeError, RuntimeError, OverflowError) as error:
                    errors.append({"page": number + 1, "error": type(error).__name__})
                    continue
                if found:
                    charts.append(
                        {
                            "schema": SCHEMA,
                            "paper_id": paper_key(path.stem),
                            "split": split,
                            "pdf_file": path.name,
                            "pdf_sha256": fingerprint,
                            "page_number": number + 1,
                            "charts": found,
                        }
                    )
    except (ValueError, RuntimeError, OSError) as exc:
        errors.append({"page": 0, "error": type(exc).__name__})
    return charts, pages, errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split in ("train", "dev", "test"):
        parser.add_argument("--" + split, type=Path, required=True)
    parser.add_argument("--extra-train", type=Path, action="append", default=[])
    parser.add_argument("--pdf-dir", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    folds = {}
    for fold, paths in (
        ("train", [args.train, *args.extra_train]),
        ("dev", [args.dev]),
        ("test", [args.test]),
    ):
        for path in paths:
            for r in jsonl(path):
                p = paper_key(r["paper_id"])
                if p in folds and folds[p] != fold:
                    raise ValueError("论文跨越不同数据划分")
                folds[p] = fold
    known = {}
    for root in args.pdf_dir:
        for path in sorted(root.glob("*.pdf")):
            pid = paper_key(path.stem)
            if pid in folds:
                known.setdefault(pid, path)
    jobs = [(folds[p], path) for p, path in sorted(known.items())]
    args.out.mkdir(parents=True, exist_ok=False)
    results = []
    counts = Counter()
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (split, path), (found, pages, failed) in zip(jobs, pool.map(scan, jobs), strict=True):
            results.extend(found)
            counts[split + "/pdfs"] += 1
            counts[split + "/pages"] += pages
            counts[split + "/matched_pages"] += len(found)
            errors.extend({"pdf": path.name, **x} for x in failed)
    path = args.out / "geometry.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as dest:
        for record in results:
            dest.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        "schema": SCHEMA,
        "geometry_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "counts": counts,
        "errors": errors,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in receipt.items() if k != "errors"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
