"""生成有独立作图底稿和 PDF 原页的教学练习，仅供训练与受控评测。"""

import argparse
import hashlib
import json
import random
from io import BytesIO
from pathlib import Path

import pymupdf
from PIL import Image
from reportlab.pdfgen.canvas import Canvas

from research_agent.multimodal import render_page
from scripts.local_vlm_vector_charts import SCHEMA, chart_views, extract_charts
from scripts.prepare_local_vlm_data import validate_answer

LABELS = (
    "Atlas",
    "Boreal",
    "Cedar",
    "Delta",
    "Elm",
    "Flint",
    "Grove",
    "Hazel",
    "Iris",
    "Jade",
    "Kite",
    "Larch",
    "Maple",
    "Nacre",
    "Onyx",
    "Pine",
    "Quartz",
    "Reed",
    "Slate",
    "Tern",
    "Umber",
    "Vale",
    "Willow",
    "Xenon",
    "Yarrow",
    "Zinc",
    "Amber",
    "Birch",
    "Coral",
    "Dune",
    "Echo",
    "Fern",
    "Glen",
    "Holly",
    "Indigo",
    "Juniper",
    "Kelvin",
    "Linen",
)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def authored_pdf(rng, index):
    binary = BytesIO()
    c = Canvas(binary, pagesize=(500, 620), invariant=True)
    c.setTitle(f"Synthetic chart exercise {index}")
    pages = []
    digits = rng.sample(range(1, 17), 5)
    for fig in digits:
        count = rng.randrange(5, 10)
        labels = rng.sample(LABELS, count)
        values = rng.sample(range(10, 95, 5), count)
        x0 = rng.randrange(58, 78)
        y0 = rng.randrange(275, 335)
        width = rng.randrange(286, 347)
        height = rng.randrange(125, 179)
        step = width / count
        bar_width = step * rng.uniform(0.52, 0.70)
        c.setFont("Helvetica-Bold", 14)
        c.drawString(45, 573, "Controlled chart exercise")
        c.setFont("Helvetica", 9)
        c.drawString(45, 550, "Synthetic measurements for reading practice.")
        c.setLineWidth(0.7)
        c.line(x0, y0, x0 + width, y0)
        c.line(x0, y0, x0, y0 + height)
        c.setFont("Helvetica", 7)
        for value in (0, 25, 50, 75, 100):
            tick = y0 + height * value / 100
            c.line(x0 - 2, tick, x0, tick)
            c.drawRightString(x0 - 4, tick - 2, str(value))
        c.saveState()
        c.translate(x0 - 23, y0 + height / 2)
        c.rotate(90)
        c.drawCentredString(0, 0, "Score")
        c.restoreState()
        color = (rng.uniform(0.1, 0.55), rng.uniform(0.25, 0.65), rng.uniform(0.2, 0.7))
        for i, (label, value) in enumerate(zip(labels, values, strict=True)):
            x = x0 + (i + 0.5) * step
            c.setFillColorRGB(*color)
            c.rect(x - bar_width / 2, y0, bar_width, height * value / 100, fill=1, stroke=0)
            c.setFillColorRGB(0, 0, 0)
            c.setFont("Helvetica", 7)
            c.drawCentredString(x, y0 - 10, label)
        c.setFont("Helvetica", 9)
        c.drawString(x0 - 4, y0 - 30, f"Figure {fig}: Scores of the displayed categories.")
        c.setFont("Helvetica", 8)
        c.drawString(45, 45, "Teaching fixture. The values were generated for this exercise.")
        c.showPage()
        pages.append({"figure": f"Figure {fig}", "labels": labels, "values": values})
    c.save()
    return binary.getvalue(), pages


def page_source(pdf, doc, number, authored, paper, out, images, training):
    page = doc[number - 1]
    charts = extract_charts(page)
    if len(charts) != 1 or charts[0]["figure"] != authored["figure"]:
        raise ValueError(f"{paper} 无法从绘制后的原页独立恢复图号")
    chart = charts[0]
    extracted = [x["label"] for x in chart["bars"]]
    if extracted != authored["labels"]:
        raise ValueError(f"{paper} 横轴标签与作图底稿不一致")
    ratios = [b["height_pt"] / value for b, value in zip(chart["bars"], authored["values"], strict=True)]
    if max(ratios) - min(ratios) > 0.003:
        raise ValueError("柱形高度与独立的原始数值不成比例")
    original = render_page(pdf, number)
    raw = original
    extension = "png"
    if training:
        with Image.open(BytesIO(original)) as img:
            img.thumbnail((592, 592), Image.Resampling.LANCZOS)
            encoded = BytesIO()
            img.convert("RGB").save(encoded, format="JPEG", quality=88)
            raw = encoded.getvalue()
            extension = "jpg"
    rel = f"assets/{sha(raw)}.{extension}"
    if not (out / rel).is_file():
        (out / rel).write_bytes(raw)
    images[number] = rel
    source = {
        "source_id": "P1",
        "kind": "page_image",
        "title": f"合成读图练习 {paper}",
        "document_id": paper,
        "page_number": number,
        "locator": f"第 {number} 页",
        "source_scope": "明确标注的合成训练练习",
        "pdf_sha256": sha(pdf),
        "image_sha256": sha(raw),
        "original_image_sha256": sha(original),
        "text": page.get_text(),
        "pdf_vector_charts": {
            "schema": SCHEMA,
            "pdf_sha256": sha(pdf),
            "page_number": number,
            "charts": charts,
        },
    }
    (view,) = chart_views(source)
    for item, fn in (("tallest_labels", max), ("shortest_labels", min)):
        if view[item] != [authored["labels"][authored["values"].index(fn(authored["values"]))]]:
            raise ValueError("几何测量与绘图前已知的极值标签不一致")
    return source


def collect(folder, split, papers, seed):
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "assets").mkdir()
    (folder / "pdfs").mkdir()
    rows = []
    originals = []
    for index in range(papers):
        rng = random.Random(seed + index)
        paper = f"synthetic-bars-{split}-{index:04d}"
        pdf, authored = authored_pdf(rng, index)
        (folder / "pdfs" / f"{paper}.pdf").write_bytes(pdf)
        originals.append({"paper_id": paper, "sha256": sha(pdf), "pages": authored})
        images = {}
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            pages = [
                page_source(pdf, doc, j, a, paper, folder, images, split == "train")
                for j, a in enumerate(authored, 1)
            ]
        for task in range(4):
            which = (index + task) % len(authored)
            a = authored[which]
            names, vals = a["labels"], a["values"]
            figure = a["figure"]
            num = figure.split()[1]
            zh = (index + task // 2) % 2 == 0
            if task == 0:
                question = (
                    f"图 {num} 中，哪个类别的柱子最高？请保留图中标签。"
                    if zh
                    else f"Which category has the tallest bar in {figure}?"
                )
                answer = names[vals.index(max(vals))]
            elif task == 1:
                question = (
                    f"图 {num} 里得分最低的是哪一类？请写原标签。"
                    if zh
                    else f"Which category has the lowest score in {figure}?"
                )
                answer = names[vals.index(min(vals))]
            elif task == 2:
                x, y = rng.sample(range(len(names)), 2)
                question = (
                    f"根据图 {num}，{names[x]} 和 {names[y]} 哪一类的得分更高？"
                    if zh
                    else f"Between {names[x]} and {names[y]}, which scores higher in {figure}?"
                )
                answer = names[x if vals[x] > vals[y] else y]
            else:
                question = (
                    f"根据图 {num}，哪个类别的得分最高？请写图中的名称。"
                    if zh
                    else f"Using {figure}, name the category with the highest score."
                )
                answer = None
            count = 1 + (index + task) % 4
            others = [k for k in range(len(pages)) if k != which]
            available = (
                rng.sample(others, count) if answer is None else [which, *rng.sample(others, count - 1)]
            )
            rng.shuffle(available)
            sources = []
            assets = {}
            selected = None
            for position, k in enumerate(available, 1):
                sid = f"P{position}"
                sources.append({**pages[k], "source_id": sid})
                assets[sid] = images[k + 1]
                if k == which:
                    selected = sid
            label = (
                {
                    "status": "answerable",
                    "claims": [{"text": answer, "references": [{"source_id": selected, "quote": ""}]}],
                }
                if answer
                else {"status": "insufficient", "claims": []}
            )
            if not validate_answer(label, sources, list(assets.items())):
                raise ValueError("练习引用无效")
            rows.append(
                {
                    "id": f"{paper}:{task}",
                    "paper_id": paper,
                    "origin": "synthetic-vector-exercise",
                    "task": "answer",
                    "payload": {"question": question, "sources": sources, "history": []},
                    "images": assets,
                    "target": label,
                    "provenance": {
                        "type": "synthetic-training-exercise",
                        "gold_from": "independent authoring values",
                        "pdf": f"pdfs/{paper}.pdf",
                        "seed": seed + index,
                        "figure": figure,
                        "exercise": task,
                    },
                }
            )
    for name, data in (("samples.jsonl", rows), ("authoring.jsonl", originals)):
        with (folder / name).open("x", encoding="utf-8", newline="\n") as dest:
            for r in data:
                dest.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    receipt = {
        "split": split,
        "papers": papers,
        "pages": papers * 5,
        "rows": len(rows),
        "seed": seed,
        "kind": "synthetic teaching fixtures",
        "samples_sha256": sha((folder / "samples.jsonl").read_bytes()),
        "authoring_sha256": sha((folder / "authoring.jsonl").read_bytes()),
    }
    (folder / "manifest.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    parser.add_argument("--papers", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    collect(args.out, args.split, args.papers, args.seed)


if __name__ == "__main__":
    main()
