"""G 组配对清单。真实页面只读，合成 PDF、标签和评估在独立目录。"""

import hashlib
import json
import random
from pathlib import Path

ROOT = Path("training_g")
SOURCE = "97f55dcf95acfce510e99b3043913632a39f0c87524f0a6220c8647293644b73"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def swaps(rows, audits):
    links = {}
    for audit in audits:
        k, parent = audit["id"], audit["original"]
        a, b = rows[parent], rows[k]
        changed = {c["source_id"] for c in audit["changes"]}
        refs = [{r["source_id"] for r in c["references"]} for c in a["target"]["claims"]]
        removed = [i for i, s in enumerate(refs) if s & changed]
        if (
            k in links
            or a["origin"] != "real_top8"
            or b["origin"] != "controlled_page_swap"
            or a["paper_id"] != b["paper_id"]
            or a["payload"]["question"] != b["payload"]["question"]
            or not removed
            or sorted(audit["removed"]) != removed
            or a["target"] == b["target"]
            or (len(removed) == len(refs)) != (b["target"]["status"] == "insufficient")
        ):
            raise ValueError(k)
        before, after = ({s["source_id"]: s for s in x["payload"]["sources"]} for x in (a, b))
        if before.keys() != after.keys() or {p for p in before if before[p] != after[p]} != changed:
            raise ValueError(k)
        for item in audit["changes"]:
            p = item["source_id"]
            if (
                item["before"] != before[p]["image_sha256"]
                or item["after"] != after[p]["image_sha256"]
                or item["before"] in {s["image_sha256"] for s in after.values()}
            ):
                raise ValueError(k)
        for c in b["target"]["claims"]:
            if any(r["source_id"] in changed for r in c["references"]):
                raise ValueError(k)
        links[k] = parent
    return links


def design(index, split):
    rng = random.Random(f"G-v1/{split}/{index}")
    chart = index % 2
    labels = rng.sample(list("ABCDEFGH" if split == "train" else "JKMNPQRS"), 5)
    cols = rng.sample(["Accuracy", "Recall", "Precision", "F1", "Score"], 3)
    values = rng.sample(range(250, 990), 15)
    grid = [values[i : i + 3] for i in range(0, 15, 3)]
    i, j = rng.sample(range(5), 2)
    col = 0 if chart else rng.randrange(3)
    high = index % 4 == 3
    if high:
        i = max(range(5), key=lambda r: grid[r][col])
        j = rng.choice([r for r in range(5) if r != i])
        q = rng.choice([f"Which model has the highest {cols[col]}?", f"哪个模型的 {cols[col]} 最高？"])
    else:
        q = rng.choice(
            [f"What is the {cols[col]} of Model {labels[i]}?", f"模型 {labels[i]} 的 {cols[col]} 是多少？"]
        )
    for side in range(2):
        answer = "Model " + labels[i if not side else j] if high else f"{grid[i][col] / 10:.1f}%"
        yield dict(
            chart=chart,
            labels=labels,
            cols=cols,
            values=[r[:] for r in grid],
            question=q,
            answer=answer,
            high=high,
            column=col,
            row=i,
        )
        grid[i][col], grid[j][col] = grid[j][col], grid[i][col]


def render(d, index, split, side):
    import pymupdf as pdf

    key = f"G-{split}-{index:04d}-{side}"
    hold = split == "hold"
    color = [(0.12, 0.36, 0.55), (0.20, 0.49, 0.35), (0.60, 0.32, 0.18)][index % 3]
    if hold:
        color = (0.37, 0.23, 0.53)
    doc = pdf.open()
    page = doc.new_page(width=640, height=420)

    def put(x, y, s, sz=16):
        page.insert_text((x, y), s, fontsize=sz, fontname="helv")

    put(32, 37, "Synthetic benchmark   /   " + ("Figure 1" if d["chart"] else "Table 1"), 19)
    if d["chart"]:
        put(32, 68, d["cols"][0] + " (%)")
        for i, label in enumerate(d["labels"]):
            v = d["values"][i][0] / 10
            x = 52 + i * 115
            y = 347 - v * 2.42
            page.draw_rect((x, y, x + 68, 347), color=None, fill=color)
            put(x + 8, y - 10, f"{v:.1f}%")
            put(x + 1, 373, "Model " + label)
        page.draw_line((30, 347), (605, 347))
    else:
        for j, name in enumerate(["Method", *d["cols"]]):
            put(50 + j * 145, 96, name)
        page.draw_line((32, 111), (608, 111), color=color, width=2)
        for i, label in enumerate(d["labels"]):
            y = 145 + i * 50
            put(50, y, "Model " + label)
            for j, v in enumerate(d["values"][i]):
                put(195 + j * 145, y, f"{v / 10:.1f}%")
            page.draw_line((32, y + 13), (608, y + 13), color=color, width=0.5)
    if d["answer"] not in page.get_text():
        raise ValueError(key)
    raw = doc.tobytes(no_new_id=True)
    png = page.get_pixmap().tobytes()
    doc.close()
    directory = ROOT / "synthetic" / split
    (directory / (key + ".pdf")).write_bytes(raw)
    path = directory / (key + ".png")
    path.write_bytes(png)
    src = dict(
        source_id="P1",
        kind="page_image",
        document_id="synthetic",
        page_number=1,
        title="合成图表训练与诊断",
        locator="第 1 页",
        source_scope="模拟数据",
        text="",
        pdf_sha256=sha(raw),
        image_sha256=sha(png),
        text_evidence=[],
    )
    return dict(
        id=key,
        origin="synthetic_cf",
        paper_id=key[:-2],
        task="answer",
        payload=dict(question=d["question"], sources=[src]),
        images={"P1": str(path.relative_to(ROOT) if hold else path)},
        target=dict(
            status="answerable", claims=[dict(text=d["answer"], references=[dict(source_id="P1", quote="")])]
        ),
    )


def main():
    raw = Path("C16.jsonl").read_bytes()
    if sha(raw) != SOURCE:
        raise ValueError("C16 版本错误")
    rows = {r["id"]: r for r in map(json.loads, raw.splitlines())}
    links = swaps(rows, map(json.loads, Path("real-swaps-audit.jsonl").read_bytes().splitlines()))
    if len(links) != 344 or len(rows) != 7864:
        raise ValueError("换页样本缺失")
    seen = set()
    for split, count in (("train", 480), ("hold", 48)):
        (ROOT / "synthetic" / split).mkdir(parents=True)
        with (ROOT / f"{split}.jsonl").open("x") as file:
            for i in range(count):
                a, b = [render(d, i, split, side) for side, d in enumerate(design(i, split))]
                if a["target"] == b["target"]:
                    raise ValueError(i)
                for row in [a, b]:
                    h = row["payload"]["sources"][0]["image_sha256"]
                    if h in seen:
                        raise ValueError("图像重复")
                    seen.add(h)
                    print(json.dumps(row, ensure_ascii=False), file=file)
                if split == "train":
                    links[a["id"]] = b["id"]
    (ROOT / "pairs.json").write_text(json.dumps(links, indent=2))
    print(dict(pairs=len(links), real=344, synthetic=480, hold=48))


if __name__ == "__main__":
    main()
