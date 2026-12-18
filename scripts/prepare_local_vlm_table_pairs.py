"""用有出处的 SPIQA 问答和有行列坐标的原表读数建立独立训练、开发题对。"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pymupdf

from scripts.local_vlm_pdf_tables import numeric_lookups
from scripts.prepare_local_vlm_data import (
    INSUFFICIENT,
    figure_key,
    figure_pages,
    jsonl,
    match_page,
    stable_key,
    visual_answer_row,
)
from scripts.prepare_local_vlm_figure_pairs import exact_figure, rendered_source


def build(args):
    files = {path.name: path for directory in args.pdf_dir for path in directory.glob("*.pdf")}
    tables = {(r["pdf_sha256"], r["page_number"]): r for r in jsonl(args.tables)}
    root = args.input.parent.resolve()
    rows = [r for r in jsonl(args.input) if r["origin"] == f"spiqa-{args.split}" and r["task"] == "answer"]
    heldout = {r["paper_id"] for path in args.exclude for r in jsonl(path)}
    if any(row["paper_id"] in heldout for row in rows):
        raise ValueError("论文跨越不同的数据划分")
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "pages-v9").mkdir()
    pages = defaultdict(dict)
    for row in rows:
        for s in row["payload"]["sources"]:
            pages[row["paper_id"]][s["page_number"]] = (s, row["images"][s["source_id"]])

    @lru_cache(maxsize=32)
    def full_pdf(paper, fingerprint):
        data = files[paper + ".pdf"].read_bytes()
        if hashlib.sha256(data).hexdigest() != fingerprint:
            raise ValueError("原始 PDF 的指纹不一致")
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return [p.get_text() for p in doc]

    @lru_cache(maxsize=None)
    def page_asset(paper, number):
        source, image = pages[paper][number]
        prepared, rel = rendered_source(args.out, source, image, root, native=args.split == "dev")
        prepared["source_id"] = "P1"
        if meta := tables.get((source["pdf_sha256"], number)):
            prepared["pdf_tables"] = meta
        return prepared, rel

    counts = Counter()
    pairs = []
    seen = set()

    def add(kind, key, paper, number, label, q, answer, trace):
        if key in seen:
            return
        seen.add(key)
        source, _ = pages[paper][number]
        doc = full_pdf(source["document_id"], source["pdf_sha256"])
        fk = figure_key(label)
        options = [
            n for n in pages[paper] if n != number and doc[n - 1].strip() and not exact_figure(doc[n - 1], fk)
        ]
        if not options:
            counts["no_safe_withdrawal"] += 1
            return
        # Prefer another real table when possible, using only the supplied pages of the same paper.
        wrong = min(
            options, key=lambda n: ((source["pdf_sha256"], n) not in tables, stable_key(f"{key}/{n}"))
        )
        for n, positive in ((number, True), (wrong, False)):
            s, rel = page_asset(paper, n)
            row = visual_answer_row(
                f"table-v22:{kind}:{key}:{'present' if positive else 'withdrawn'}",
                paper,
                q,
                answer,
                [s],
                {"P1": rel},
                "P1",
                kind,
                provenance={
                    "question_id": key,
                    "pdf_sha256": source["pdf_sha256"],
                    "annotated_page": number,
                    "supplied_page": n,
                    "table": label,
                    **trace,
                },
            )
            if not positive:
                row["target"] = INSUFFICIENT
            pairs.append(row)
        counts[kind] += 1

    for row in rows:
        ev = row.get("evidence", {})
        key = figure_key(ev.get("figure", ""))
        if not key or key[0] != "table" or row["target"].get("status") != "answerable":
            continue
        paper, number = row["paper_id"], ev["page"]
        source, _ = pages[paper][number]
        raw = full_pdf(source["document_id"], source["pdf_sha256"])
        hit = match_page(figure_pages(raw), ev["figure"], ev["caption"])
        if not hit or hit[0] != number:
            continue
        label = f"Table {key[1]}"
        answer = row["target"]["claims"][0]["text"]
        add(
            "spiqa-machine-table",
            row["id"],
            paper,
            number,
            label,
            f"For {label} in this paper, {row['payload']['question']}",
            answer,
            {"annotation": "SPIQA machine-generated train or validation QA", "parent_id": row["id"]},
        )
    for paper, available in sorted(pages.items()):
        for n, (source, _) in sorted(available.items()):
            meta = tables.get((source["pdf_sha256"], n))
            for table in (meta or {}).get("tables", []):
                label = table["table"]
                terms = sorted(
                    numeric_lookups(table), key=lambda k: stable_key(f"{paper}/{n}/{label}/{k[:2]}")
                )
                for i, (row_name, column, value, bbox) in enumerate(terms[:4]):
                    key = f"{paper}:{n}:{label}:{stable_key(str((row_name, column)))[:12]}"
                    question = (
                        f"在 {label} 中，行「{row_name}」、列「{column}」的印刷数值是多少？"
                        if i % 2 == 0
                        else f"In {label}, what value is printed in row '{row_name}' and column '{column}'?"
                    )
                    add(
                        "pdf-cell-lookup",
                        key,
                        paper,
                        n,
                        label,
                        question,
                        value,
                        {
                            "annotation": "programmatic lookup from PDF words and cell boundaries",
                            "row_label": row_name,
                            "column_label": column,
                            "cell_bbox_pt": bbox,
                        },
                    )
    paths = {"samples": pairs}
    for kind in ("spiqa-machine-table", "pdf-cell-lookup"):
        paths[kind] = [r for r in pairs if r["origin"] == kind]
    for kind, selection in paths.items():
        with (args.out / f"{kind}.jsonl").open("x", encoding="utf-8", newline="\n") as file:
            for row in selection:
                file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    result = {
        "split": args.split,
        "pairs": counts,
        "rows": len(pairs),
        "unique_papers": len({r["paper_id"] for r in pairs}),
        "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "tables_sha256": hashlib.sha256(args.tables.read_bytes()).hexdigest(),
        "sample_sha256": hashlib.sha256((args.out / "samples.jsonl").read_bytes()).hexdigest(),
    }
    (args.out / "manifest.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("input", "tables", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--pdf-dir", type=Path, action="append", required=True)
    parser.add_argument("--split", choices=("train", "dev"), required=True)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
