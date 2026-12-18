"""在候选原页上批量核对表格，再固定含真实单元格的研究输入。"""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

from scripts.local_vlm_pdf_tables import SCHEMA, extract_tables, table_views
from scripts.prepare_local_vlm_data import jsonl, paper_key


def scan_source(job):
    path, expected, pages = job
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        return [], 0, ["fingerprint"]
    out = []
    errors = []
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        for n in sorted(pages):
            try:
                tables = extract_tables(doc[n - 1])
                if tables:
                    out.append(
                        {
                            "schema": SCHEMA,
                            "pdf_file": path.name,
                            "pdf_sha256": expected,
                            "page_number": n,
                            "tables": tables,
                        }
                    )
            except (ValueError, TypeError, RuntimeError, IndexError) as error:
                errors.append(f"{n}:{type(error).__name__}")
    return out, len(pages), errors


def scan(args):
    wanted = defaultdict(set)
    names = {}
    for path in args.input:
        for row in jsonl(path):
            for s in row["payload"]["sources"]:
                if s["kind"] != "page_image":
                    continue
                wanted[s["pdf_sha256"]].add(s["page_number"])
                names[s["pdf_sha256"]] = paper_key(s["document_id"].split(":")[-1])
    by_name = defaultdict(list)
    for root in args.pdf_dir:
        for path in root.glob("*.pdf"):
            by_name[paper_key(path.stem)].append(path)
    jobs = []
    missing = []
    for fingerprint, pages in wanted.items():
        found = next(
            (
                p
                for p in by_name[names[fingerprint]]
                if hashlib.sha256(p.read_bytes()).hexdigest() == fingerprint
            ),
            None,
        )
        if found:
            jobs.append((found, fingerprint, pages))
        else:
            missing.append(fingerprint)
    args.out.mkdir(parents=True, exist_ok=False)
    entries = []
    errors = []
    count = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for (path, _, _), (rows, n, failed) in zip(jobs, pool.map(scan_source, jobs), strict=True):
            entries.extend(rows)
            count += n
            errors.extend(f"{path.name}:{e}" for e in failed)
    dest = args.out / "tables.jsonl"
    with dest.open("x", encoding="utf-8", newline="\n") as file:
        for r in sorted(entries, key=lambda r: (r["pdf_sha256"], r["page_number"])):
            file.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        "schema": SCHEMA,
        "original_pdfs": len(jobs),
        "unavailable_pdfs": len(missing),
        "checked_pages": count,
        "pages_with_tables": len(entries),
        "tables": sum(len(r["tables"]) for r in entries),
        "errors": errors,
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "errors"}))


def attach(args):
    by_page = {(r["pdf_sha256"], r["page_number"]): r for r in jsonl(args.tables)}
    root = args.input.parent.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    seen = set()
    counts = Counter()
    dest = args.out / "samples.jsonl"
    with dest.open("x", encoding="utf-8", newline="\n") as file:
        for row in jsonl(args.input):
            row.pop("evidence_packet", None)
            changed = False
            for s in row["payload"]["sources"]:
                if s["kind"] != "page_image":
                    continue
                rel = row["images"][s["source_id"]]
                source = (root / rel).resolve(strict=True)
                target = (args.out / rel).resolve()
                if not source.is_relative_to(root) or not target.is_relative_to(args.out.resolve()):
                    raise ValueError("页图超出数据集目录")
                if rel not in seen:
                    if hashlib.sha256(source.read_bytes()).hexdigest() != s["image_sha256"]:
                        raise ValueError("页图指纹与输入不一致")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(source, target)
                    seen.add(rel)
                if info := by_page.get((s["pdf_sha256"], s["page_number"])):
                    s["pdf_tables"] = info
                    table_views(s)
                    changed = True
            counts["changed"] += int(changed)
            counts["rows"] += 1
            file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        "counts": counts,
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "table_sha256": hashlib.sha256(args.tables.read_bytes()).hexdigest(),
        "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    scanner = subs.add_parser("scan")
    scanner.add_argument("--input", type=Path, action="append", required=True)
    scanner.add_argument("--pdf-dir", type=Path, action="append", required=True)
    scanner.add_argument("--workers", type=int, default=3)
    att = subs.add_parser("attach")
    att.add_argument("--input", type=Path, required=True)
    att.add_argument("--tables", type=Path, required=True)
    for sub in (att, scanner):
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (scan if args.command == "scan" else attach)(args)


if __name__ == "__main__":
    main()
