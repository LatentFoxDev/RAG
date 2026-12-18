"""对已冻结的问答逐页读取印刷表内原行，保留原题、原页、候选顺序和标注。"""

import argparse
import hashlib
import json
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import pymupdf

from scripts.local_vlm_table_lines import LEGACY_SCHEMA, SCHEMA, extract_table_lines, line_views
from scripts.prepare_local_vlm_data import jsonl


def build(args):
    root = Path.cwd().resolve()
    pdfs = {}
    schema = LEGACY_SCHEMA if args.historical_layout else SCHEMA
    for directory in args.pdf_dir:
        directory = directory.resolve(strict=True)
        if not directory.is_relative_to(root):
            raise ValueError("原 PDF 存档目录超出当前工程")
        for pdf in directory.glob("*.pdf"):
            with pdf.open("rb") as stream:
                pdfs.setdefault(hashlib.file_digest(stream, "sha256").hexdigest(), pdf)
    for path in args.plan:
        for item in json.loads(path.read_bytes()):
            pdf = Path(item["file"]).resolve(strict=True)
            if not pdf.is_relative_to(root):
                raise ValueError("原 PDF 必须属于当前工程")
            pdfs[item["paper_id"]] = pdf
    for path in args.index:
        for item in jsonl(path):
            pdf = pdfs.get(item["pdf_sha256"]) or Path(item["pdf_file"]).resolve(strict=True)
            if not pdf.is_relative_to(root):
                raise ValueError("表格索引中的原 PDF 超出当前工程")
            pdfs[item["pdf_sha256"]] = pdf
    args.out.mkdir(parents=True, exist_ok=False)
    stats, cached, docs, files = Counter(), {}, {}, set()
    with ExitStack() as stack, (args.out / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for row in jsonl(args.data):
            changed, marked = False, False
            for source in row["payload"]["sources"]:
                if source["kind"] != "page_image":
                    continue
                sha, n = source["pdf_sha256"], source["page_number"]
                if args.allow_missing_pdfs and sha not in pdfs and source["document_id"] not in pdfs:
                    stats["unavailable_pdf_occurrences"] += 1
                    continue
                if sha not in docs:
                    pdf = pdfs.get(sha) or pdfs[source["document_id"]]
                    with pdf.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                            raise ValueError("原 PDF 与冻结样本指纹不相符")
                    docs[sha] = stack.enter_context(pymupdf.open(pdf))
                if (sha, n) not in cached:
                    cached[sha, n] = extract_table_lines(
                        docs[sha][n - 1], preserve_math=not args.historical_layout
                    )
                tables = cached[sha, n]
                if tables:
                    source["pdf_table_lines"] = {
                        "schema": schema,
                        "pdf_sha256": sha,
                        "page_number": n,
                        "tables": tables,
                    }
                    line_views(source)
                    changed = True
                    prov = row.get("provenance", {})
                    marked |= n == prov.get("gold_page")
            for source in row["payload"]["sources"]:
                if source["kind"] != "page_image":
                    continue
                relative = Path(row["images"][source["source_id"]])
                original = (args.data.parent / relative).resolve(strict=True)
                target = (args.out / relative).resolve()
                if not original.is_relative_to(args.data.parent.resolve()) or not target.is_relative_to(
                    args.out.resolve()
                ):
                    raise ValueError("页图超出冻结数据目录")
                if target not in files:
                    with original.open("rb") as stream:
                        if hashlib.file_digest(stream, "sha256").hexdigest() != source["image_sha256"]:
                            raise ValueError("源页图指纹不符")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(original, target)
                    files.add(target)
            if "evidence_packet" in row:
                # 编号包在训练冻结或原生推理时重建，避免落入旧的输入快照。
                del row["evidence_packet"]
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            stats["records"] += 1
            stats["records_with_lines"] += changed
            stats["annotated_page_has_some_table_lines"] += marked
    report = {
        "format": schema,
        "source_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256((args.out / "samples.jsonl").read_bytes()).hexdigest(),
        "pages": len(cached),
        "pages_with_lines": sum(bool(t) for t in cached.values()),
        "tables": sum(map(len, cached.values())),
        **stats,
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--plan", type=Path, action="append", default=[])
    parser.add_argument("--index", type=Path, action="append", default=[])
    parser.add_argument("--pdf-dir", type=Path, action="append", default=[])
    parser.add_argument("--allow-missing-pdfs", action="store_true")
    parser.add_argument("--historical-layout", action="store_true")
    build(parser.parse_args())
