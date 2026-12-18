"""把作者标出的图表与正文原段绑定到问题，同时保留同篇真实干扰页。"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pymupdf

from research_agent.evidence import normalize
from research_agent.multimodal import render_page
from research_agent.retrieval import rank_chunks
from scripts.local_vlm_passages import answer_labels, make_input, paragraph_intervals
from scripts.local_vlm_pdf_tables import SCHEMA, extract_tables
from scripts.prepare_local_vlm_data import INSUFFICIENT, figure_pages, match_page, stable_key, validate_answer
from scripts.prepare_local_vlm_figure_pairs import exact_figure


def genuine_unanswerable(paper):
    examples = [
        qa
        for qa in paper["qas"]
        if qa["answers"]
        and all(a["answer"].get("unanswerable") is True for a in qa["answers"])
        and 8 <= len(qa["question"].strip()) <= 350
    ]
    return min(examples, key=lambda q: stable_key("v29-missing/" + q["question_id"]), default=None)


def body_evidence(paper, item):
    sources, references = [], []
    if sum(len(para["text"]) for para in item["body"]) > 3700:
        return None
    for j, para in enumerate(item["body"], 1):
        text = para["text"]
        if len(normalize(text)) < 8:
            return None
        sid = "T" + str(j)
        locator = f"{para['section']}，原文第 {para['paragraph_index'] + 1} 段"
        sources.append(
            {
                "source_id": sid,
                "kind": "chunk",
                "document_id": paper,
                "chunk_id": "qasper:" + hashlib.sha256(text.encode()).hexdigest(),
                "locator": locator,
                "source_scope": "QASPER 官方全文原段",
                "title": paper,
                "text": text,
                "paragraph_sha256": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
        parts = [text[start:end] for start, end in paragraph_intervals(text)]
        if any(len(normalize(s)) < 8 for s in parts):
            return None
        references.extend({"source_id": sid, "quote": s} for s in parts)
    if len(references) > 5:
        return None
    return sources, references


def build(args):
    plan = json.loads((args.sources / "plan.json").read_bytes())
    downloads = {x["paper_id"]: x for x in json.loads((args.sources / "downloads.json").read_bytes())}
    if len(downloads) != len(plan):
        raise ValueError("原 PDF 获取还没有结束")
    meta = json.loads((args.sources / "selection.json").read_bytes())
    docs = {}
    for p in (args.train, args.dev):
        raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != meta["source_sha256"][p.name]:
            raise ValueError("QASPER 原始发布材料发生了变化")
        docs.update(json.loads(raw))
    args.out.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    files = {}
    for split in ("train", "dev"):
        folder = args.out / split
        (folder / "assets").mkdir(parents=True)
        files[split] = {"natural": [], "named": []}
    seen = set()
    for entry in plan:
        paper, split = entry["paper_id"], entry["split"]
        folder = args.out / split
        if "sha256" not in downloads[paper]:
            counts[split + "/pdf_unavailable"] += 1
            continue
        raw = Path(entry["file"]).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if sha != downloads[paper]["sha256"]:
            raise ValueError("原 PDF 指纹改变")
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            texts = [p.get_text() for p in doc]
            figure_index = figure_pages(texts)
            pool = [
                {
                    "id": str(i),
                    "document_id": paper,
                    "title": "",
                    "locator": f"第 {i} 页",
                    "text": normalize(t),
                }
                for i, t in enumerate(texts, 1)
                if t.strip()
            ]
            cached = {}

            def asset(n):
                if n not in cached:
                    image = render_page(raw, n)
                    fp = hashlib.sha256(image).hexdigest()
                    rel = f"assets/{fp}.png"
                    if not (folder / rel).exists():
                        (folder / rel).write_bytes(image)
                    source = {
                        "kind": "page_image",
                        "document_id": paper,
                        "title": docs[paper]["title"],
                        "locator": f"第 {n} 页",
                        "page_number": n,
                        "pdf_sha256": sha,
                        "image_sha256": fp,
                        "source_scope": "arXiv 论文原始 PDF 页",
                        "text": normalize(texts[n - 1])[:1500],
                    }
                    tables = extract_tables(doc[n - 1])
                    if tables:
                        source["pdf_tables"] = {
                            "schema": SCHEMA,
                            "pdf_sha256": sha,
                            "page_number": n,
                            "tables": tables,
                        }
                    cached[n] = (source, rel)
                return cached[n]

            added_negative = False
            for item in entry["items"]:
                f = item["float"]
                mapped = match_page(figure_index, f["file"], f["caption"])
                if not mapped:
                    counts[split + "/float_not_uniquely_mapped"] += 1
                    continue
                body = body_evidence(paper, item)
                if body is None:
                    counts[split + "/full_annotation_exceeds_reference_budget"] += 1
                    continue
                key = (paper, normalize(item["question"]).casefold())
                if key in seen:
                    counts[split + "/duplicate_question"] += 1
                    continue
                page, fk, _ = mapped
                ranked = [int(r["id"]) for r in rank_chunks(item["question"], pool, limit=len(pool))]
                distractor = next(
                    (n for n in ranked if n != page and not exact_figure(texts[n - 1], fk)), None
                )
                if distractor is None:
                    counts[split + "/no_same_paper_distractor"] += 1
                    continue
                seen.add(key)
                source_list, refs = body
                imgs = {}
                positions = sorted(
                    [page, distractor], key=lambda n: stable_key(item["question_id"] + "/" + str(n))
                )
                for j, n in enumerate(positions, 1):
                    source, rel = asset(n)
                    sid = "P" + str(j)
                    source_list.append({**source, "source_id": sid})
                    imgs[sid] = rel
                    if n == page:
                        refs.append({"source_id": sid, "quote": ""})
                gold = {"status": "answerable", "claims": [{"text": item["answer"], "references": refs}]}
                option = item["question"]
                label = f"{'Figure' if fk[0] == 'figure' else 'Table'} {fk[1]}"
                qid = item["question_id"]
                prov = {
                    "paper_id": paper,
                    "raw_question": option,
                    "question_id": qid,
                    "qasper_annotation": item["source_annotation_id"],
                    "figure_file": f["file"],
                    "original_caption": f["caption"],
                    "pdf_sha256": sha,
                    "gold_page": page,
                    "candidate_pages": positions,
                    "qasper_body_paragraphs": len(item["body"]),
                    "original_pdf_url": downloads[paper]["url"],
                }
                for arm, question in (
                    ("natural", option),
                    ("named", f"Using {label} in this paper, {option}"),
                ):
                    payload = {"question": question, "sources": source_list}
                    _, bound = make_input(payload, imgs)
                    if not validate_answer(gold, source_list, list(imgs.items())) or not answer_labels(
                        gold, source_list, bound
                    ):
                        raise ValueError("人工标记的来源或原文无法绑定")
                    files[split][arm].append(
                        {
                            "id": "qasper-visual-v29:" + qid,
                            "paper_id": paper,
                            "origin": "qasper-human-visual-body" if item["body"] else "qasper-human-visual",
                            "task": "answer",
                            "payload": payload,
                            "images": imgs,
                            "target": gold,
                            "provenance": prov,
                        }
                    )
                counts[split + ("/joint" if item["body"] else "/visual")] += 1
                if not added_negative and (neg := genuine_unanswerable(docs[paper])):
                    negative = {
                        "id": "qasper-visual-v29:absent:" + neg["question_id"],
                        "paper_id": paper,
                        "origin": "qasper-author-unanswerable",
                        "task": "answer",
                        "payload": {"question": neg["question"].strip(), "sources": source_list},
                        "images": imgs,
                        "target": INSUFFICIENT,
                        "provenance": {
                            "question_id": neg["question_id"],
                            "pdf_sha256": sha,
                            "source_annotation": "all available QASPER answers mark the paper unanswerable",
                            "paired_positive": qid,
                            "candidate_pages": positions,
                        },
                    }
                    for arm in files[split].values():
                        arm.append(negative)
                    added_negative = True
                    counts[split + "/author_unanswerable"] += 1
    record = {"source_plan": meta["plan_sha256"], "counts": counts, "files": {}}
    for split, arms in files.items():
        for arm, rows in arms.items():
            path = args.out / split / (arm + ".jsonl")
            with path.open("x", encoding="utf-8", newline="\n") as f:
                for sample in rows:
                    f.write(json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + "\n")
            record["files"][split + "/" + arm] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.out / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("sources", "out", "train", "dev"):
        parser.add_argument("--" + k, type=Path, required=True)
    build(parser.parse_args())
