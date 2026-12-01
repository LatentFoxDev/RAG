"""Compare actual PDF text-layer extraction to a second parser for diagnostics."""

import argparse
import json
import re
import sqlite3
import unicodedata
from pathlib import Path

import pymupdf


def words(text):
    return set(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sample = json.loads((args.output / "sample.json").read_text(encoding="utf-8"))
    setup = json.loads((args.output / "workbench-setup.json").read_text(encoding="utf-8"))
    db = sqlite3.connect(args.output / "isolated-workbench/research.sqlite")
    rows = []
    for paper in sample["documents"]:
        uid = setup["document_ids"][paper["document_id"]]
        pages = dict(
            db.execute(
                "SELECT page_number,text FROM pdf_pages WHERE project_id=? AND document_id=?",
                (setup["project_id"], uid),
            )
        )
        with pymupdf.open(args.output / paper["relative_path"]) as doc:
            if len(pages) != len(doc):
                raise ValueError("Stored and source PDF page counts differ")
            for index, page in enumerate(doc, 1):
                alternative = page.get_text()
                stored = pages[index]
                alt_words, stored_words = words(alternative), words(stored)
                rows.append(
                    {
                        "paper_id": paper["document_id"],
                        "page": index,
                        "pypdf_chars": len(stored),
                        "pymupdf_chars": len(alternative),
                        "pymupdf_word_overlap_fraction": len(alt_words & stored_words) / len(alt_words)
                        if alt_words
                        else None,
                        "replacement_characters_pypdf": stored.count("\ufffd"),
                    }
                )
    db.close()
    comparable = [r for r in rows if r["pymupdf_word_overlap_fraction"] is not None]
    report = {
        "pages": len(rows),
        "pages_empty_actual_extraction": sum(not r["pypdf_chars"] for r in rows),
        "pages_actual_empty_other_at_least_100_chars": sum(
            not r["pypdf_chars"] and r["pymupdf_chars"] >= 100 for r in rows
        ),
        "pages_overlap_below_half": sum(r["pymupdf_word_overlap_fraction"] < 0.5 for r in comparable),
        "mean_word_overlap": sum(r["pymupdf_word_overlap_fraction"] for r in comparable) / len(comparable)
        if comparable
        else None,
        "note": "Neither parser is ground truth; word overlap is a discrepancy screening signal, not an accuracy score.",
        "per_page": rows,
    }
    target = args.output / "pdf-extraction-audit.json"
    with target.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({k: v for k, v in report.items() if k != "per_page"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
