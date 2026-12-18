"""Map evaluation-only CharXiv questions to their original arXiv PDF pages."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pymupdf

from research_agent.evidence import normalize
from research_agent.retrieval import tokenize
from scripts.prepare_local_vlm_data import (
    FIGURE,
    INSUFFICIENT,
    digest,
    figure_key,
    figure_pages,
    jsonl,
    make_review,
    paper_key,
    stable_key,
    store_image,
    visual_answer_row,
    write_split,
)

REVISION = "7ebe88f78dee387691551f071abcb2b9e1a8025b"
SOURCE_ID = re.compile(r"\d{4}\.\d{4,5}(?:v[0-9]+)?\Z")
TEX = re.compile(r"\\(?:label|cite[tp]?|ref)\{[^}]+\}|\\[a-zA-Z]+|[{}$~]")
WORDS = re.compile(r"[a-z]{3,}")
STOP = {"the", "from", "with", "and", "for", "this", "that", "are", "using", "used", "figure"}


def caption_terms(text):
    return set(WORDS.findall(TEX.sub(" ", text).casefold())) - STOP


def plan_items(inputs, excluded, count):
    metadata = json.loads((inputs / "image_metadata_val.json").read_bytes())
    questions = json.loads((inputs / "reasoning_val.json").read_bytes())
    eligible = []
    for chart_id, item in metadata.items():
        paper = item["paper_id"]
        question, answer = questions[chart_id]["query"], questions[chart_id]["answer"]
        if (
            chart_id == "0"
            or item["category"] not in {"cs", "eess", "stat", "math"}
            or not SOURCE_ID.fullmatch(paper)
            or paper_key(paper) in excluded
            or not isinstance(answer, str)
            or not 1 <= len(answer.strip()) <= 60
            or not isinstance(question, str)
            or len(caption_terms(item["caption"])) < 7
        ):
            continue
        eligible.append({**item, "chart": chart_id, "question": question, "answer": normalize(answer)})
    selected = {}
    for item in sorted(eligible, key=lambda row: stable_key("charxiv-holdout/" + row["chart"])):
        selected.setdefault(paper_key(item["paper_id"]), item)
    return list(selected.values())[:count]


def locate(captions, target):
    terms = caption_terms(target)
    ranking = []
    for key, candidates in captions.items():
        if key[0] != "figure":
            continue
        for page, text in candidates:
            common = len(terms & caption_terms(text))
            if common >= 6:
                ranking.append((common / len(terms), page, key, text))
    ranking.sort(reverse=True)
    if not ranking or ranking[0][0] < 0.64:
        return None
    best = ranking[0]
    if any((row[1], row[2]) != (best[1], best[2]) and best[0] - row[0] < 0.14 for row in ranking[1:]):
        return None
    return best


def original_source(output, item, pdf, texts, index):
    paper = item["paper_id"]
    relative, image_sha, _ = store_image(output, paper, index, pdf)
    source = {
        "source_id": "P1",
        "kind": "page_image",
        "document_id": paper,
        "title": normalize(item["title"]),
        "page_number": index,
        "locator": f"p. {index}",
        "text": texts[index - 1][:2600],
        "pdf_sha256": digest(pdf),
        "image_sha256": image_sha,
    }
    return source, {"P1": relative}


def compile_items(items, pdf_dir, output):
    rows, audit = [], []
    for item in items:
        paper = item["paper_id"]
        if not SOURCE_ID.fullmatch(paper):
            raise ValueError(f"Invalid arXiv ID: {paper}")
        target = pdf_dir / f"{paper}.pdf"
        if not target.is_file():
            continue
        pdf = target.read_bytes()
        with pymupdf.open(stream=pdf, filetype="pdf") as document:
            texts = [page.get_text() for page in document]
        found = locate(figure_pages(texts), item["caption"])
        if not found:
            continue
        score, page, figure, caption = found
        figure_label = f"Figure {figure[1]}"
        question = f"For {figure_label} in the paper, {item['question']}"
        rid = f"charxiv-val:{paper}:{item['chart']}"
        source, images = original_source(output, item, pdf, texts, page)
        answer = visual_answer_row(
            rid, paper, question, item["answer"], [source], images, "P1", "charxiv-original"
        )
        claims = answer["target"]["claims"]
        rows.extend([answer, make_review(answer, claims, {"P1"}, "supported", "review-charxiv-supported")])
        answer_pattern = re.compile(rf"(?<!\w){re.escape(item['answer'])}(?!\w)", re.I)
        possible = [
            (index, text)
            for index, text in enumerate(texts, 1)
            if index != page
            and len(text.strip()) > 300
            and not any(figure_key(match.group(0)) == figure for match in FIGURE.finditer(text))
            and not answer_pattern.search(normalize(text))
        ]
        replacement = None
        if possible:
            terms = set(tokenize(question))
            replacement, _ = max(possible, key=lambda row: (len(terms & set(tokenize(row[1]))), -row[0]))
            distractor, other_images = original_source(output, item, pdf, texts, replacement)
            missing = {
                **answer,
                "id": rid + ":wrong-page",
                "origin": "charxiv-wrong-page",
                "payload": {**answer["payload"], "sources": [distractor]},
                "images": other_images,
                "target": INSUFFICIENT,
            }
            rows.extend(
                [missing, make_review(missing, claims, {"P1"}, "insufficient", "review-charxiv-wrong-page")]
            )
        audit.append(
            {
                "chart": item["chart"],
                "paper": paper,
                "url": f"https://arxiv.org/abs/{paper}",
                "page": page,
                "replacement": replacement,
                "figure": figure_label,
                "overlap": round(score, 4),
                "pdf_sha256": source["pdf_sha256"],
                "full_page_sha256": source["image_sha256"],
                "caption_prefix": normalize(caption[:135]),
                "question": question,
                "annotation": item["answer"],
            }
        )
    return rows, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    planning = sub.add_parser("plan")
    planning.add_argument("--inputs", type=Path, required=True)
    planning.add_argument("--exclude", type=Path, action="append", required=True)
    planning.add_argument("--count", type=int, default=48)
    planning.add_argument("--out", type=Path, required=True)
    compiling = sub.add_parser("compile")
    compiling.add_argument("--plan", type=Path, required=True)
    compiling.add_argument("--pdfs", type=Path, required=True)
    compiling.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        excluded = {paper_key(row["paper_id"]) for file in args.exclude for row in jsonl(file)}
        selected = plan_items(args.inputs, excluded, args.count)
        with args.out.open("x", encoding="utf-8") as file:
            json.dump(selected, file, ensure_ascii=False, indent=2)
        print(
            json.dumps(
                {"planned": len(selected), "categories": Counter(item["category"] for item in selected)}
            )
        )
        return
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "images").mkdir()
    items = json.loads(args.plan.read_bytes())
    rows, audit = compile_items(items, args.pdfs, args.out)
    if not rows:
        raise ValueError("No uniquely matched CharXiv questions with a verified PDF page")
    result = write_split(args.out / "charxiv-original-pages.jsonl", rows)
    manifest = {
        "upstream_revision": REVISION,
        "dataset_use": "evaluation only",
        **result,
        "paper_provenance": audit,
    }
    (args.out / "charxiv-provenance.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
