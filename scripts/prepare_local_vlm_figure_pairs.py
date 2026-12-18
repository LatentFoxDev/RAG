"""Build matched figure-answer and missing-page supervision from training papers."""

import argparse
import json
import re
from collections import Counter
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf
from PIL import Image

from research_agent.evidence import normalize
from research_agent.multimodal import render_page
from research_agent.retrieval import tokenize
from scripts.prepare_local_vlm_data import (
    FIGURE,
    INSUFFICIENT,
    digest,
    figure_key,
    figure_pages,
    jsonl,
    make_review,
    match_page,
    stable_key,
    write_split,
)
from scripts.prepare_local_vlm_figure_crops import figure_clip


def open_paper(pdf_dir, sid):
    if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", sid):
        raise ValueError(f"Invalid source paper: {sid}")
    file = pdf_dir / f"{sid}.pdf"
    if not file.is_file():
        return None
    raw = file.read_bytes()
    with pymupdf.open(stream=raw, filetype="pdf") as pdf:
        texts = [page.get_text() for page in pdf]
    return raw, texts


def exact_figure(text, key):
    return any(figure_key(item.group(0)) == key for item in FIGURE.finditer(text))


def rendered_source(directory, source, image, images_root, *, native):
    cache = directory / "pages-v9"
    expected = source["image_sha256"]
    original = (images_root / image).resolve(strict=True)
    if not original.is_relative_to(images_root):
        raise ValueError("An original page lies outside the frozen data directory")
    data = original.read_bytes()
    if digest(data) != expected:
        raise ValueError("An original page image did not match the frozen source")
    return bounded_image(cache, source, data, native=native)


def bounded_image(cache, source, original, *, native):
    original_sha = digest(original)
    if original_sha != source["image_sha256"]:
        raise ValueError("The prepared image does not match the original PDF rendering")
    extension = "png" if native else "jpg"
    file = cache / f"{original_sha}.{extension}"
    if not file.exists():
        if native:
            file.write_bytes(original)
        else:
            with Image.open(BytesIO(original)) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
                rgb.save(file, format="JPEG", quality=87, optimize=True)
    return {
        **source,
        "title": f"{source['title']} [arXiv {source['document_id']}]",
        "original_image_sha256": original_sha,
        "image_sha256": digest(file.read_bytes()),
    }, f"pages-v9/{file.name}"


def row_with_pages(row, question, evidence, status, suffix):
    sources, paths = zip(*evidence, strict=True)
    return {
        **row,
        "id": row["id"] + f":{suffix}",
        "origin": suffix,
        "payload": {"question": question, "sources": list(sources), "history": []},
        "images": {s["source_id"]: path for s, path in zip(sources, paths, strict=True)},
        "target": row["target"] if status == "answerable" else INSUFFICIENT,
    }


def build_variants(args, eligible):
    control, same_paper, audit = [], [], []
    seen = set()
    for row in eligible:
        if row["paper_id"] in seen or len(audit) >= args.pairs:
            continue
        claims = row["target"]["claims"]
        if len(claims) != 1 or len(claims[0]["references"]) != 1:
            continue
        answer = normalize(claims[0]["text"])
        if len(answer) < 6 or not any(char.isalpha() for char in answer):
            continue
        gold_id = claims[0]["references"][0]["source_id"]
        sources = {source["source_id"]: source for source in row["payload"]["sources"]}
        gold = sources[gold_id]
        try:
            paper = open_paper(args.pdf_dir, gold["document_id"])
        except (ValueError, pymupdf.FileDataError):
            continue
        if paper is None:
            continue
        pdf, text = paper
        if digest(pdf) != gold["pdf_sha256"]:
            raise ValueError("The PDF differs from the frozen source")
        annotation = row["evidence"]
        found = match_page(figure_pages(text), annotation["figure"], annotation["caption"])
        if not found or found[0] != gold["page_number"]:
            continue
        _, key, _ = found
        label = f"{key[0].title()} {key[1]}"
        if args.require_crop:
            if not label.startswith("Figure "):
                continue
            with pymupdf.open(stream=pdf, filetype="pdf") as document:
                if figure_clip(document[gold["page_number"] - 1], label) is None:
                    continue
        question = f"For {label} in arXiv paper {gold['document_id']}, {row['payload']['question']}"
        original_page_numbers = {source["page_number"] for source in sources.values()}

        # A retained page and the replacement both lack the named figure, and both are original.
        def absent(page):
            raw = text[page - 1]
            return (
                bool(raw.strip())
                and not exact_figure(raw, key)
                and answer.casefold() not in normalize(raw).casefold()
            )

        retained = next(
            (s for s in sources.values() if s["source_id"] != gold_id and absent(s["page_number"])), None
        )
        if retained is None:
            continue
        query_terms = set(tokenize(question))
        candidates = [i for i in range(1, len(text) + 1) if i not in original_page_numbers and absent(i)]
        if not candidates:
            continue
        replacement_page = max(candidates, key=lambda i: (len(query_terms & set(tokenize(text[i - 1]))), -i))
        different = max(
            (item for item in eligible if item["paper_id"] != row["paper_id"]),
            key=lambda item: (
                len(query_terms & set(tokenize(item["payload"]["sources"][0]["title"]))),
                stable_key(item["id"]),
            ),
        )
        alt = next(
            (
                s
                for s in different["payload"]["sources"]
                if answer.casefold() not in normalize(s["text"]).casefold()
            ),
            None,
        )
        if alt is None:
            continue
        replacement_png = render_page(pdf, replacement_page)
        replacement = {
            **gold,
            "page_number": replacement_page,
            "locator": f"第 {replacement_page} 页",
            "text": normalize(text[replacement_page - 1])[:1500],
            "image_sha256": digest(replacement_png),
        }
        native = args.split == "dev"
        base = rendered_source(args.out, gold, row["images"][gold_id], args.images_root, native=native)
        shared = rendered_source(
            args.out, retained, row["images"][retained["source_id"]], args.images_root, native=native
        )
        alternate = rendered_source(
            args.out, alt, different["images"][alt["source_id"]], args.images_root, native=native
        )
        alternate = ({**alternate[0], "source_id": gold_id}, alternate[1])
        hard = bounded_image(args.out / "pages-v9", replacement, replacement_png, native=native)

        def image_order(one):
            return sorted([one, shared], key=lambda item: item[0]["source_id"])

        positive = row_with_pages(row, question, image_order(base), "answerable", "figure-positive")
        normal = row_with_pages(row, question, image_order(alternate), "insufficient", "figure-other-paper")
        strict = row_with_pages(row, question, image_order(hard), "insufficient", "figure-same-paper")
        positive_review = make_review(positive, claims, {gold_id}, "supported", "review-figure-supported")
        control.extend(
            [
                positive,
                normal,
                positive_review,
                make_review(normal, claims, {gold_id}, "insufficient", "review-figure-other-paper"),
            ]
        )
        same_paper.extend(
            [
                positive,
                strict,
                positive_review,
                make_review(strict, claims, {gold_id}, "insufficient", "review-figure-same-paper"),
            ]
        )
        audit.append(
            {
                "pair": row["id"],
                "paper": row["paper_id"],
                "figure": label,
                "gold_page": gold["page_number"],
                "retained_page": retained["page_number"],
                "replacement_page": replacement_page,
                "other_paper": alt["document_id"],
                "other_page": alt["page_number"],
                "pdf_sha256": gold["pdf_sha256"],
                "positive_original_png_sha256": base[0]["original_image_sha256"],
                "same_paper_original_png_sha256": hard[0]["original_image_sha256"],
                "replacement_checked": "entire extracted page has neither the stated figure reference nor the reference answer span",
            }
        )
        seen.add(row["paper_id"])
    return control, same_paper, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("train", "prior", "dev", "test", "pdf-dir", "images-root", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=44)
    parser.add_argument("--split", choices=("train", "dev"), default="train")
    parser.add_argument(
        "--require-crop", action="store_true", help="Limit the study to figures with verified crop bounds"
    )
    args = parser.parse_args()
    args.images_root = args.images_root.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "pages-v9").mkdir()
    prior = {row["id"] for row in jsonl(args.prior)}
    data, excluded = (args.train, args.dev) if args.split == "train" else (args.dev, args.train)
    heldout = {row["paper_id"] for path in (excluded, args.test) for row in jsonl(path)}
    eligible = sorted(
        (row for row in jsonl(data) if row["origin"] == f"spiqa-{args.split}" and row["id"] not in prior),
        key=lambda row: stable_key("figure-v9/" + row["id"]),
    )
    if any(row["paper_id"] in heldout for row in eligible):
        raise ValueError("The selector attempted to use a held-out paper")
    control, same_paper, audit = build_variants(args, eligible)
    if not audit:
        raise ValueError("No verified figure pairs")
    names = {"control": "figure-v9-control.jsonl", "same-paper": "figure-v9-same-paper.jsonl"}
    summary = {
        "pairs": len(audit),
        "candidate_counts": {
            name: write_split(args.out / names[name], rows)
            for name, rows in (("control", control), ("same-paper", same_paper))
        },
        "figures": Counter(item["figure"].split()[0] for item in audit),
        "source_split": args.split,
        "crop_eligible_only": args.require_crop,
        "base_split_sha256": digest(data.read_bytes()),
        "base_training_sha256": digest(args.prior.read_bytes()),
        "pair_provenance": audit,
    }
    manifest = args.out / "figure-v9-manifest.json"
    manifest.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    archive_path = args.out / "figure-v9-training.zip"
    with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in (
            manifest,
            *(args.out / value for value in names.values()),
            *sorted((args.out / "pages-v9").iterdir()),
        ):
            archive.write(path, path.relative_to(args.out).as_posix())
    print(
        json.dumps(
            {
                **{key: value for key, value in summary.items() if key != "pair_provenance"},
                "archive_bytes": archive_path.stat().st_size,
                "archive_sha256": digest(archive_path.read_bytes()),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
