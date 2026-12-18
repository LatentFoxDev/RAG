"""核对 QASPER 自然问句、研究者所选图表和正文段落，并固定原始 PDF 的获取清单。"""

import argparse
import hashlib
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import pymupdf

from research_agent.evidence import normalize
from scripts.prepare_local_vlm_data import figure_key, jsonl, paper_key, stable_key


def answer_text(annotation):
    if annotation.get("unanswerable"):
        return ""
    if annotation.get("yes_no") is not None:
        return "Yes" if annotation["yes_no"] else "No"
    return annotation.get("free_form_answer", "").strip() or ", ".join(annotation.get("extractive_spans", []))


def visual_annotations(paper):
    captions = {normalize(f["caption"]): f for f in paper["figures_and_tables"] if f["caption"]}
    paragraphs = {
        normalize(text): (section["section_name"], i, text)
        for section in paper["full_text"]
        for i, text in enumerate(section["paragraphs"])
        if text
    }
    for qa in paper["qas"]:
        q = qa["question"].strip()
        if not 8 <= len(q) <= 350:
            continue
        for rec in qa["answers"]:
            annotation = rec["answer"]
            answer = answer_text(annotation)
            if not 0 < len(answer) <= 235:
                continue
            selected = [normalize(e) for e in annotation["evidence"] if e and e.strip()]
            floats = [
                e.removeprefix("FLOAT SELECTED: ") for e in selected if e.startswith("FLOAT SELECTED: ")
            ]
            rest = [e for e in selected if not e.startswith("FLOAT SELECTED: ")]
            if (
                len(floats) != 1
                or floats[0] not in captions
                or len(rest) > 2
                or any(e not in paragraphs for e in rest)
            ):
                continue
            ref = captions[floats[0]]
            if not figure_key(ref["file"]):
                continue
            if len(rest) != len(set(rest)):
                continue
            yield {
                "question_id": qa["question_id"],
                "question": q,
                "answer": answer,
                "float": ref,
                "body": [
                    {
                        "section": paragraphs[e][0],
                        "paragraph_index": paragraphs[e][1],
                        "text": paragraphs[e][2],
                    }
                    for e in rest
                ],
                "source_annotation_id": rec.get("annotation_id"),
            }
            break


def plan(args):
    excluded = {paper_key(r["paper_id"]) for p in args.exclude for r in jsonl(p)}
    original = {}
    for d in args.pdf_dir:
        for p in d.glob("*.pdf"):
            original.setdefault(paper_key(p.stem), p)
    chosen, used = [], set(excluded)
    counts = {}
    for label, src, limit in (("train", args.train, args.train_papers), ("dev", args.dev, args.dev_papers)):
        possible = []
        for key, paper in json.loads(src.read_bytes()).items():
            pid = paper_key(key)
            if pid in used or not re.fullmatch(r"\d{4}\.\d{4,5}", pid):
                continue
            items = list(visual_annotations(paper))
            if items:
                possible.append((pid not in original, stable_key("qasper-natural-v29/" + pid), pid, items))
        counts[label] = {
            "eligible_papers": len(possible),
            "local_papers": sum(not x[0] for x in possible),
            "eligible_questions": sum(len(x[3]) for x in possible),
        }
        for _, _, pid, items in sorted(possible)[:limit]:
            used.add(pid)
            chosen.append(
                {
                    "split": label,
                    "paper_id": pid,
                    "items": items,
                    "file": str(original.get(pid) or args.out / "pdfs" / (pid + ".pdf")),
                }
            )
    args.out.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(chosen, ensure_ascii=False, indent=2).encode()
    dest = args.out / "plan.json"
    if dest.exists() and dest.read_bytes() != blob:
        raise ValueError("已冻结的论文或题目发生变化")
    dest.write_bytes(blob)
    meta = {
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (args.train, args.dev)},
        "plan_sha256": hashlib.sha256(blob).hexdigest(),
        "counts": counts,
        "requested_papers": len(chosen),
        "selected_items": dict(
            Counter(
                (s["split"] + "/" + ("joint" if i["body"] else "visual")) for s in chosen for i in s["items"]
            )
        ),
    }
    (args.out / "selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta))


def fetch(args):
    chosen = json.loads((args.out / "plan.json").read_bytes())
    (args.out / "pdfs").mkdir(exist_ok=True)
    records = []
    for item in chosen:
        pid, file = item["paper_id"], Path(item["file"]).resolve()
        url = "https://arxiv.org/pdf/" + pid
        try:
            if not file.exists():
                if not file.is_relative_to((args.out / "pdfs").resolve()):
                    raise ValueError("原文件缺失且不属于本次下载目录")
                try:
                    request = urllib.request.Request(
                        url, headers={"User-Agent": "ResearchAgent/1.0 (academic evidence verification)"}
                    )
                    with urllib.request.urlopen(request, timeout=18) as res:
                        raw = res.read(16 * 1024**2 + 1)
                    if len(raw) > 16 * 1024**2 or not raw.startswith(b"%PDF-"):
                        raise ValueError("未得到合适的 PDF")
                    with pymupdf.open(stream=raw, filetype="pdf") as doc:
                        if len(doc) < 2:
                            raise ValueError("原文档缺页")
                    with file.open("xb") as f:
                        f.write(raw)
                finally:
                    time.sleep(3)
            raw = file.read_bytes()
            records.append(
                {
                    "paper_id": pid,
                    "split": item["split"],
                    "url": url,
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "bytes": len(raw),
                }
            )
        except (ValueError, OSError) as exc:
            records.append({"paper_id": pid, "split": item["split"], "url": url, "error": type(exc).__name__})
        tmp = args.out / "downloads.partial"
        tmp.write_text(json.dumps(records, indent=2), encoding="utf-8")
        tmp.replace(args.out / "downloads.json")
    print(json.dumps({"selected": len(chosen), "verified": sum("sha256" in i for i in records)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("plan")
    for k in ("out", "train", "dev"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pdf-dir", action="append", type=Path, required=True)
    p.add_argument("--exclude", action="append", type=Path, required=True)
    p.add_argument("--train-papers", type=int, default=55)
    p.add_argument("--dev-papers", type=int, default=16)
    p = sub.add_parser("fetch")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"plan": plan, "fetch": fetch}[args.action](args)


if __name__ == "__main__":
    main()
