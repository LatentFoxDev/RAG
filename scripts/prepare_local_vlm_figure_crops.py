"""Produce a figure-crop training arm while preserving the original questions and references."""

import argparse
import json
import re
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pymupdf
from PIL import Image, ImageDraw

from scripts.prepare_local_vlm_data import digest, jsonl, write_split


def figure_clip(page, label):
    number = label.removeprefix("Figure ")
    starts = re.compile(rf"^Fig(?:ure)?\.?\s*{re.escape(number)}(?![\d.-])\s*[:：.]", re.I)
    captions = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:
            continue
        text = " ".join("".join(span["text"] for span in line["spans"]) for line in block["lines"]).strip()
        if starts.match(text):
            captions.append(pymupdf.Rect(block["bbox"]))
    if len(captions) != 1:
        return None
    caption = captions[0]
    vector = [drawing["rect"] for drawing in page.get_drawings() if drawing["type"] in {"f", "fs"}]
    candidates = [(pymupdf.Rect(item["bbox"]), True) for item in page.get_image_info()]
    candidates.extend((rect, False) for rect in vector)
    good = []
    for rect, embedded in candidates:
        gap = caption.y0 - rect.y1
        overlap = min(caption.x1, rect.x1) - max(caption.x0, rect.x0)
        if not (0 <= gap <= 38 and overlap >= caption.width * 0.6 and rect.height >= 38):
            continue
        if not rect.width <= min(page.rect.width * 0.95, caption.width * 1.4):
            continue
        contained = sum(piece in rect and piece.get_area() < 0.8 * rect.get_area() for piece in vector)
        if embedded or contained >= 3:
            good.append((gap, -rect.get_area(), rect))
    if not good:
        return None
    _, _, visual = min(good, key=lambda match: (match[0], match[1]))
    combined = visual | caption
    return pymupdf.Rect(combined.x0 - 4, combined.y0 - 4, combined.x1 + 4, combined.y1 + 4) & page.rect


def match_crops(args, evidence):
    paths = args.out / "pages-v10"
    paths.mkdir()
    results = {}
    for item in evidence:
        if not item["figure"].startswith("Figure "):
            continue
        ident = item["pair"].split(":", 2)[1]
        if not re.fullmatch(r"\d{4}\.\d{4,5}(?:v\d+)?", ident):
            raise ValueError(f"Invalid paper ID {ident}")
        file = args.pdf_dir / f"{ident}.pdf"
        pdf = file.read_bytes()
        if digest(pdf) != item["pdf_sha256"]:
            raise ValueError(f"Source PDF changed for {ident}")
        with pymupdf.open(stream=pdf, filetype="pdf") as document:
            page = document[item["gold_page"] - 1]
            clip = figure_clip(page, item["figure"])
            if not clip:
                continue
            scale = min(300 / 72, 1450 / max(clip.width, clip.height))
            if scale <= 0:
                continue
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False, colorspace=pymupdf.csRGB
            )
            image = Image.open(BytesIO(pixmap.tobytes("png"))).convert("RGB")
        if min(image.size) < 150 or image.width * image.height > 2_400_000:
            continue
        name = f"{ident}-{item['gold_page']}-{item['figure'].split()[1]}.{'png' if args.native else 'jpg'}"
        target = paths / name
        if args.native:
            image.save(target, format="PNG")
        else:
            image.thumbnail((896, 896), Image.Resampling.LANCZOS)
            image.save(target, format="JPEG", quality=88, optimize=True)
        results[item["pair"]] = {
            "paper": item["paper"],
            "label": item["figure"],
            "page": item["gold_page"],
            "pdf_sha256": item["pdf_sha256"],
            "original_image_sha256": item["positive_original_png_sha256"],
            "image": f"pages-v10/{name}",
            "image_sha256": digest(target.read_bytes()),
            "clip": list(clip),
        }
    return results


def contact_sheet(output, results):
    width, height, columns = 240, 216, 4
    size = ((len(results) + columns - 1) // columns) * height
    sheet = Image.new("RGB", (columns * width, max(size, height)), "white")
    draw = ImageDraw.Draw(sheet)
    for index, info in enumerate(results.values()):
        left, top = (index % columns) * width, (index // columns) * height
        with Image.open(output / info["image"]) as thumbnail:
            thumbnail.thumbnail((width - 10, height - 33), Image.Resampling.LANCZOS)
            sheet.paste(thumbnail, (left + 5, top + 5))
        draw.text(
            (left + 5, top + height - 25), f"{info['paper']} p{info['page']} {info['label']}", fill="black"
        )
    sheet.save(output / "crop-inspection.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--native", action="store_true", help="Keep the crops as PNG for deployment evaluation"
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    manifest_path = args.data / "figure-v9-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    crops = match_crops(args, manifest["pair_provenance"])
    source = args.data / "figure-v9-same-paper.jsonl"
    rows = list(jsonl(source))
    replacements = 0
    for row in rows:
        origin = row["origin"]
        if origin not in {"figure-positive", "review-figure-supported"}:
            continue
        pair = row["id"].split(":figure-positive", 1)[0]
        crop = crops.get(pair)
        if not crop:
            continue
        sources = [
            s
            for s in row["payload"]["sources"]
            if s["original_image_sha256"] == crop["original_image_sha256"]
        ]
        if len(sources) != 1:
            raise ValueError(f"Could not identify the original figure source for {pair}")
        source_row = sources[0]
        source_row["image_sha256"] = crop["image_sha256"]
        source_row["visual_crop"] = {key: crop[key] for key in ("clip", "page", "label")}
        row["images"][source_row["source_id"]] = crop["image"]
        replacements += 1
    contact_sheet(args.out, crops)
    cropped = args.out / "figure-v10-cropped.jsonl"
    receipt = {
        "crops": crops,
        "replaced_rows": replacements,
        "full_page_sha256": digest(source.read_bytes()),
        "cropped": write_split(cropped, rows),
    }
    record = args.out / "figure-v10-manifest.json"
    record.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    archive_path = args.out / "figure-v10-crops.zip"
    with ZipFile(archive_path, "x", compression=ZIP_DEFLATED, compresslevel=3) as archive:
        for path in (cropped, record, *sorted((args.out / "pages-v10").iterdir())):
            archive.write(path, path.relative_to(args.out).as_posix())
    print(
        json.dumps(
            {
                "cropped_figures": len(crops),
                "replaced_rows": replacements,
                "archive_bytes": archive_path.stat().st_size,
                "archive_sha256": digest(archive_path.read_bytes()),
                "cropped_data_sha256": receipt["cropped"]["sha256"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
