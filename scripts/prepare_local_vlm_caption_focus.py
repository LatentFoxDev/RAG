"""对已检索的真实原页，用逐行印刷图注消除单一指定图表的页码歧义。"""

import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import pymupdf

from scripts.local_vlm_evidence_format import VISUAL_COMPARISON, VISUAL_REFERENCE
from scripts.local_vlm_vector_charts import text_lines
from scripts.prepare_local_vlm_data import jsonl, paper_key

PRINTED = re.compile(r"^\s*(fig(?:ure)?\.?|table|图|表)\s*([1-9]\d*(?:[.-]\d+)*[a-z]?)\s*[:：.]\s*\S", re.I)
BARE = re.compile(r"^\s*(?:fig(?:ure)?\.?|table|图|表)\s*[1-9]\d*(?:[.-]\d+)*[a-z]?\s*[:：.]\s*$", re.I)
MULTIPLE = re.compile(
    r"(?:\b(?:figures|figs|tables)\b|\b(?:fig(?:ure)?\.?|table)|[图表])\s*\d+(?:[.-]\d+)*\s*(?:[,、&–—-]|(?:and|or|和|与|至)\s+)\s*\d+",
    re.I,
)


def canonical(label, number):
    family = "figure" if label.lower().startswith("fig") or label == "图" else "table"
    return family + " " + number.casefold()


def caption_fragments(lines):
    for line, bbox, direction in lines:
        if BARE.fullmatch(line) and abs(direction[1]) < 0.1:
            allowed = [
                (other_box[0], text, other_box)
                for text, other_box, other_dir in lines
                if 0 <= other_box[0] - bbox[2] <= 24
                and abs(other_box[1] - bbox[1]) <= 1.5
                and abs(other_box[3] - bbox[3]) <= 2
                and abs(other_dir[1]) < 0.1
                and len(text.strip()) >= 3
            ]
            if allowed:
                _, following, box = min(allowed)
                line += " " + following
                bbox = (bbox[0], min(bbox[1], box[1]), box[2], max(bbox[3], box[3]))
        if match := PRINTED.match(line):
            yield canonical(*match.groups()), {"printed": line, "bbox_pt": list(bbox)}


def unique_source(payload, pages):
    question, sources = payload["question"], payload["sources"]
    if (
        VISUAL_COMPARISON.search(question)
        or MULTIPLE.search(question)
        or any(s["kind"] != "page_image" for s in sources)
    ):
        return None
    refs = list(VISUAL_REFERENCE.finditer(question))
    if any(re.match(r"^(?:[a-zA-Z]|\s*\([a-zA-Z]\))", question[m.end() :]) for m in refs):
        return None
    names = {canonical(m["label"], m["number"]) for m in refs}
    if len(names) != 1 or len({s["pdf_sha256"] for s in sources}) != 1:
        return None
    matches = []
    for s in sources:
        record = pages.get((s["pdf_sha256"], s["page_number"]))
        if record is None:
            return None
        if names & set(record["captions"]):
            matches.append(s["source_id"])
    return matches[0] if len(matches) == 1 else None


def index(args):
    wanted = defaultdict(set)
    names = {}
    for path in args.input:
        for r in jsonl(path):
            for s in r["payload"]["sources"]:
                if s["kind"] == "page_image":
                    wanted[s["pdf_sha256"]].add(s["page_number"])
                    names[s["pdf_sha256"]] = paper_key(s["document_id"].split(":")[-1])
    by_name = defaultdict(list)
    for root in args.pdf_dir:
        for pdf in root.glob("*.pdf"):
            by_name[paper_key(pdf.stem)].append(pdf)
    out = []
    for fingerprint, numbers in wanted.items():
        for pdf in [*by_name[names[fingerprint]], *args.pdf]:
            raw = pdf.read_bytes()
            if hashlib.sha256(raw).hexdigest() != fingerprint:
                continue
            with pymupdf.open(stream=raw, filetype="pdf") as doc:
                for n in sorted(numbers):
                    labels = dict(caption_fragments(text_lines(doc[n - 1])))
                    out.append({"pdf_sha256": fingerprint, "page_number": n, "captions": labels})
            break
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8", newline="\n") as f:
        for row in sorted(out, key=lambda x: (x["pdf_sha256"], x["page_number"])):
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(json.dumps({"wanted_pages": sum(map(len, wanted.values())), "indexed_pages": len(out)}))


def focus(args):
    pages = {(r["pdf_sha256"], r["page_number"]): r for r in jsonl(args.index)}
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.input.parent.resolve()
    counts = Counter()
    audit = []
    with (args.out / "samples.jsonl").open("x", encoding="utf-8", newline="\n") as out:
        for row in jsonl(args.input):
            row.pop("evidence_packet", None)
            sources = row["payload"]["sources"]
            selected = unique_source(row["payload"], pages) if row["task"] == "answer" else None
            if selected and len(sources) > 1:
                row["payload"]["sources"] = [s for s in sources if s["source_id"] == selected]
                row["images"] = {selected: row["images"][selected]}
                counts["focused"] += 1
            audit.append(
                {"id": row["id"], "offered": [s["source_id"] for s in sources], "selected": selected}
            )
            for s in row["payload"]["sources"]:
                if s["kind"] != "page_image":
                    continue
                relative = row["images"][s["source_id"]]
                path = (root / relative).resolve(strict=True)
                target = (args.out / relative).resolve()
                if not path.is_relative_to(root) or not target.is_relative_to(args.out.resolve()):
                    raise ValueError("页图超出数据集目录")
                if not target.exists():
                    if hashlib.sha256(path.read_bytes()).hexdigest() != s["image_sha256"]:
                        raise ValueError("来源图像的指纹变化")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(path, target)
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            counts["rows"] += 1
    receipt = {
        "counts": counts,
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "index_sha256": hashlib.sha256(args.index.read_bytes()).hexdigest(),
        "decisions": audit,
    }
    (args.out / "manifest.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    collect = subs.add_parser("index")
    collect.add_argument("--input", type=Path, action="append", required=True)
    collect.add_argument("--pdf-dir", type=Path, action="append", required=True)
    collect.add_argument("--pdf", type=Path, action="append", default=[])
    project = subs.add_parser("focus")
    project.add_argument("--input", type=Path, required=True)
    project.add_argument("--index", type=Path, required=True)
    for sub in (collect, project):
        sub.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (index if args.command == "index" else focus)(args)


if __name__ == "__main__":
    main()
