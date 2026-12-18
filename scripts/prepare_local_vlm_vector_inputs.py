"""把已核验的原页柱形数据附到独立输入，保留所有来源和实际原页。"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import pymupdf

from scripts.local_vlm_vector_charts import SCHEMA, chart_views, extract_charts
from scripts.prepare_local_vlm_data import jsonl, paper_key


def original_geometry(pdf):
    raw = pdf.read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        for i, page in enumerate(doc, 1):
            charts = extract_charts(page)
            if charts:
                yield {
                    "schema": SCHEMA,
                    "pdf_file": pdf.name,
                    "paper_id": paper_key(pdf.stem),
                    "page_number": i,
                    "pdf_sha256": fingerprint,
                    "charts": charts,
                }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, action="append", default=[])
    parser.add_argument("--pdf", type=Path, action="append", default=[])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    index = {}
    for record in [
        *(r for p in args.geometry for r in jsonl(p)),
        *(r for pdf in args.pdf for r in original_geometry(pdf)),
    ]:
        k = record["pdf_sha256"], record["page_number"]
        if k in index and index[k]["charts"] != record["charts"]:
            raise ValueError("同一原页得到不同的几何记录")
        index[k] = record
    rows = jsonl(args.input)
    args.out.mkdir(parents=True, exist_ok=False)
    changed = 0
    linked = set()
    path = args.out / "samples.jsonl"
    with path.open("x", encoding="utf-8", newline="\n") as dest:
        for row in rows:
            row.pop("evidence_packet", None)
            revised = False
            for source in row["payload"]["sources"]:
                if source["kind"] != "page_image":
                    continue
                relative = row["images"][source["source_id"]]
                original = (args.input.parent / relative).resolve(strict=True)
                target = (args.out / relative).resolve()
                if not original.is_relative_to(args.input.parent.resolve()) or not target.is_relative_to(
                    args.out.resolve()
                ):
                    raise ValueError("页图超出数据集目录")
                if relative not in linked:
                    if hashlib.sha256(original.read_bytes()).hexdigest() != source["image_sha256"]:
                        raise ValueError("原页图片指纹有变")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(original, target)
                    linked.add(relative)
                if record := index.get((source["pdf_sha256"], source["page_number"])):
                    source["pdf_vector_charts"] = {
                        k: record[k] for k in ("schema", "pdf_sha256", "page_number", "charts")
                    }
                    chart_views(source)
                    revised = True
            changed += int(revised)
            dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        "schema": SCHEMA,
        "rows": len(rows),
        "changed": changed,
        "images": len(linked),
        "original_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
