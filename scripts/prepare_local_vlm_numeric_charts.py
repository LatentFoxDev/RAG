"""Prepare additional numeric chart supervision from paper-isolated SPIQA PDFs."""

import argparse
import copy
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf

from research_agent.evidence import normalize
from scripts.prepare_local_vlm_broad_replay import resize_assets
from scripts.prepare_local_vlm_data import (
    FIGURE,
    INSUFFICIENT,
    PAPER,
    digest,
    figure_key,
    jsonl,
    make_review,
    paper_key,
    remap_sources,
    review_rows,
    stable_key,
    visual_rows,
    write_split,
)

NUMBER = re.compile(r"(?<!\w)[+−-]?\d+(?:[,.]\d+)*(?:\s*%)?(?!\w)")
QUANTITATIVE = re.compile(
    r"\b(?:how (?:many|much|long)|what (?:is|was|value|score|accuracy|number|rate)|estimate)", re.I
)


def paper_records(path):
    """Decode one top-level object member at a time from the large SPIQA file."""
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as file:
        buffer = ""

        def prefix():
            nonlocal buffer
            while not (buffer := buffer.lstrip()):
                buffer = file.read(65536)
                if not buffer:
                    raise ValueError("An SPIQA JSON object ended unexpectedly")
            return buffer[0]

        def consume(token):
            nonlocal buffer
            if prefix() != token:
                raise ValueError(f"Expected {token!r} in the top-level SPIQA object")
            buffer = buffer[1:]

        def value():
            nonlocal buffer
            prefix()
            while True:
                try:
                    item, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError as error:
                    piece = file.read(65536)
                    if not piece or len(buffer) > 8 * 1024 * 1024:
                        raise ValueError("Invalid or oversized SPIQA object member") from error
                    buffer += piece
                    continue
                buffer = buffer[end:]
                return item

        consume("{")
        while prefix() != "}":
            key = value()
            if not isinstance(key, str):
                raise ValueError("An SPIQA paper key is not a string")
            consume(":")
            record = value()
            if not isinstance(record, dict):
                raise ValueError("An SPIQA paper record is not an object")
            yield key, record
            if prefix() != ",":
                break
            consume(",")
        consume("}")


def numeric_values(text):
    result = []
    for match in NUMBER.finditer(text):
        left, right = match.span()
        if (
            left >= 2
            and text[left - 2].isalpha()
            and text[left - 1] == "("
            and text[right : right + 1] == ")"
        ):
            continue
        result.append(normalize(match.group(0)).casefold().replace(",", ""))
    return result


def numeric_questions(record):
    figures = record.get("all_figures", {})
    selected = []
    for row in record.get("qa", []):
        reference = figures.get(row.get("reference"), {})
        answer = row.get("answer")
        question = row.get("question")
        if not isinstance(answer, str) or not isinstance(question, str) or not QUANTITATIVE.search(question):
            continue
        if (
            reference.get("figure_type", "").casefold() == "plot"
            and len(answer) <= 68
            and len(numeric_values(answer)) == 1
            and len(reference.get("caption", "").strip()) >= 12
        ):
            selected.append(row)
    return selected


def compile_paper(item, record, pdfs, out, audit):
    metadata = {**record, "qa": numeric_questions(record)}
    sure = [row for row in visual_rows(item, metadata, pdfs, out, audit) if row["origin"] == "spiqa-train"]
    if not sure:
        return []
    with pymupdf.open(pdfs / f"{item['paper_id']}.pdf") as original_pdf:
        page_text = [page.get_text() for page in original_pdf]
    rows = []
    for original in sure:
        key = figure_key(original["evidence"]["figure"])
        if key is None:
            continue
        claim = original["target"]["claims"][0]
        requested = original["payload"]["question"]
        mentioned = {figure_key(match.group(0)) for match in FIGURE.finditer(requested)}
        if mentioned and mentioned != {key}:
            continue
        if not mentioned:
            requested = f"In {key[0].title()} {key[1]} of this paper, {requested}"
        row = {**original, "payload": {**original["payload"], "question": requested}}
        gold_id = claim["references"][0]["source_id"]
        rows.extend([row, make_review(row, [claim], {gold_id}, "supported", "review-chart-value-supported")])
        value = numeric_values(claim["text"])[0]
        alternatives = [
            source
            for source in row["payload"]["sources"]
            if source["source_id"] != gold_id
            and key
            not in {
                figure_key(match.group(0)) for match in FIGURE.finditer(page_text[source["page_number"] - 1])
            }
            and value not in numeric_values(page_text[source["page_number"] - 1])
        ]
        if alternatives:
            sources, images, _ = remap_sources(alternatives, row["images"])
            missing = {
                **row,
                "id": row["id"] + ":wrong-number-page",
                "origin": "spiqa-wrong-number-page",
                "payload": {**row["payload"], "sources": sources},
                "images": images,
                "target": INSUFFICIENT,
            }
            rows.extend(
                [
                    missing,
                    make_review(missing, [claim], set(images), "insufficient", "review-chart-value-missing"),
                ]
            )
        rows.extend(review for review in review_rows([row]) if review["origin"] == "review-numeric")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--pdfs", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--resume-rendered", action="store_true", help="Reuse image renders from an incomplete build"
    )
    args = parser.parse_args()
    excluded = {paper_key(row["paper_id"]) for file in args.exclude for row in jsonl(file)}
    if not args.out:
        candidates = [
            paper
            for paper, record in paper_records(args.metadata)
            if PAPER.fullmatch(paper) and paper_key(paper) not in excluded and numeric_questions(record)
        ]
        picked = {}
        for paper in sorted(candidates, key=lambda key: stable_key("numeric-chart-corpus/" + key)):
            picked.setdefault(paper_key(paper), paper)
        plan = [
            {"paper_id": paper, "dataset": "train", "url": f"https://arxiv.org/pdf/{paper}"}
            for paper in list(picked.values())[: args.count]
        ]
        with args.plan.open("x", encoding="utf-8") as file:
            json.dump(plan, file, ensure_ascii=False, indent=2)
        print(json.dumps({"planned": len(plan), "eligible": len(picked)}, indent=2))
        return
    if not args.pdfs:
        parser.error("--pdfs is required when writing the dataset")
    if args.resume_rendered and any(
        (args.out / name).exists() for name in ("numeric-chart-train.jsonl", "numeric-charts-v16.zip")
    ):
        raise ValueError("An existing completed training dataset must be preserved")
    args.out.mkdir(parents=True, exist_ok=args.resume_rendered)
    for directory in ("images", "pages-numeric"):
        (args.out / directory).mkdir(exist_ok=args.resume_rendered)
    output = args.out.resolve()
    plan = json.loads(args.plan.read_bytes())
    chosen = {item["paper_id"] for item in plan}
    data = {paper: record for paper, record in paper_records(args.metadata) if paper in chosen}
    audit = Counter()
    rows = []
    for item in plan:
        if paper_key(item["paper_id"]) in excluded:
            raise ValueError(f"Unexpected overlap for {item['paper_id']}")
        rows.extend(compile_paper(item, data[item["paper_id"]], args.pdfs, output, audit))
    if not rows:
        raise ValueError("No numeric chart with authenticated original-page evidence was found")
    rows = [copy.deepcopy(row) for row in rows]
    for row in rows:
        resize_assets(row, output, output, 448, "pages-numeric")
    dataset = output / "numeric-chart-train.jsonl"
    receipt = output / "numeric-chart-manifest.json"
    with args.metadata.open("rb") as file:
        metadata_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    study = {**write_split(dataset, rows), "source_sha256": metadata_sha256, "diagnostics": audit}
    receipt.write_text(json.dumps(study, ensure_ascii=False, indent=2), encoding="utf-8")
    bundle = output / "numeric-charts-v16.zip"
    with ZipFile(bundle, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in (dataset, receipt, *sorted((output / "pages-numeric").iterdir())):
            archive.write(path, path.relative_to(output).as_posix())
    print(
        json.dumps(
            {**study, "archive_sha256": digest(bundle.read_bytes()), "bytes": bundle.stat().st_size}, indent=2
        )
    )


if __name__ == "__main__":
    main()
