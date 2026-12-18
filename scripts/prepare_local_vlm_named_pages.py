"""冻结提到具体图表的原页核验数据，并在固定开发预测上统计可核验的拒答。"""

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pymupdf

from scripts.local_vlm_named_pages import REQUIRES, original_index, page_membership, view_membership
from scripts.prepare_local_vlm_data import jsonl, paper_key


def scan_one(job):
    fp, path = job
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != fp:
        raise ValueError("原 PDF 指纹不一致")
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        return original_index(doc, fp)


def scan(args):
    names = defaultdict(set)
    for file in args.inputs:
        for r in jsonl(file):
            if not REQUIRES.search(r["payload"]["question"]):
                continue
            for s in r["payload"]["sources"]:
                if s["kind"] == "page_image":
                    names[s["pdf_sha256"]].add(paper_key(s["document_id"].split(":")[-1]))
    paths = defaultdict(list)
    for folder in args.pdf_dir:
        for p in folder.glob("*.pdf"):
            paths[paper_key(p.stem)].append(p)
    jobs = []
    for fp, possible in names.items():
        candidates = [p for name in possible for p in paths[name]] + args.pdf
        if match := next((p for p in candidates if hashlib.sha256(p.read_bytes()).hexdigest() == fp), None):
            jobs.append((fp, match))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with (
        ProcessPoolExecutor(max_workers=args.workers) as pool,
        args.out.open("x", encoding="utf-8", newline="\n") as f,
    ):
        for entry in pool.map(scan_one, sorted(jobs)):
            f.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"documents_requested": len(names), "documents_verified": len(jobs)}))


def attach(args):
    index = {r["pdf_sha256"]: r for r in jsonl(args.index)}
    root = args.input.parent.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    decisions = {}
    counts = Counter()
    with (args.out / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as f:
        for row in jsonl(args.input):
            row.pop("evidence_packet", None)
            proof = page_membership(row["payload"], index) if row["task"] == "answer" else None
            if proof:
                view_membership(row["payload"], proof)
                row["payload"]["named_page_check"] = proof
                decisions[row["id"]] = proof
                counts[proof["status"]] += 1
            for s in row["payload"]["sources"]:
                if s["kind"] != "page_image":
                    continue
                relative = row["images"][s["source_id"]]
                src = (root / relative).resolve(strict=True)
                dest = (args.out / relative).resolve()
                if not src.is_relative_to(root) or not dest.is_relative_to(args.out.resolve()):
                    raise ValueError("页图超出数据集目录")
                if not dest.exists():
                    if hashlib.sha256(src.read_bytes()).hexdigest() != s["image_sha256"]:
                        raise ValueError("图像指纹不一致")
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    os.link(src, dest)
            counts["rows"] += 1
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    (args.out / "decisions.json").write_text(json.dumps(decisions, indent=2), encoding="utf-8")
    manifest = {
        "counts": counts,
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
        "sample_sha256": hashlib.sha256((args.out / "samples.jsonl").read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest))


def replay(args):
    decisions = json.loads(args.decisions.read_bytes())
    counts = Counter()
    rows = jsonl(args.predictions)
    if set(decisions) - {r["id"] for r in rows}:
        raise ValueError("预测与已冻结的图表核验题不对应")
    for r in rows:
        if r["task"] != "answer":
            continue
        st = r["gold"]["status"]
        missing = (decisions.get(r["id"]) or {}).get("status") == "printed_outside_supplied_pages"
        counts[st + "/n"] += 1
        counts[st + "/certified_absent"] += int(missing)
        original = bool(r["scores"].get("visible_grounded" if st == "answerable" else "visible_claims"))
        counts[st + "/original"] += int(original)
        counts[st + "/with_gate"] += int(original and not missing)
    print(json.dumps(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="which", required=True)
    cmd = subs.add_parser("scan")
    cmd.add_argument("--inputs", nargs="+", type=Path, required=True)
    cmd.add_argument("--pdf-dir", action="append", type=Path, required=True)
    cmd.add_argument("--pdf", type=Path, action="append", default=[])
    cmd.add_argument("--workers", type=int, default=3)
    cmd.add_argument("--out", type=Path, required=True)
    cmd = subs.add_parser("attach")
    for k in ("input", "index", "out"):
        cmd.add_argument("--" + k, type=Path, required=True)
    cmd = subs.add_parser("replay")
    for k in ("decisions", "predictions"):
        cmd.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    {"scan": scan, "attach": attach, "replay": replay}[args.which](args)


if __name__ == "__main__":
    main()
