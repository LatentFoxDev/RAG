"""Map labelled sections to PDF pages with literal word shingles.

This post-hoc heuristic identifies pages containing text from the labelled
section, not exact answer spans or figure locations. It reads no rankings.
"""

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
import urllib.request
from pathlib import Path

REVISION = "63f6b052ff83508b08e242db42263ee708815c26"
TREE = f"https://huggingface.co/api/datasets/vectara/open_ragbench/tree/{REVISION}/pdf/arxiv/corpus"
BASE = f"https://huggingface.co/datasets/vectara/open_ragbench/resolve/{REVISION}/pdf/arxiv/corpus"


def tokens(text):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold())


def shingles(text, width=8):
    terms = tokens(text)
    result = set()
    for i in range(max(0, len(terms) - width + 1)):
        span = terms[i : i + width]
        # A pilot mapping showed bibliography strings such as "2022 et al"
        # repeating on otherwise unrelated pages. Do not use them as anchors.
        if any(re.fullmatch(r"(?:19|20)\d{2}", item) for item in span):
            continue
        if any(span[j : j + 2] == ["et", "al"] for j in range(len(span) - 1)):
            continue
        result.add(tuple(span))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--target-name", default="section-mapping-v2")
    args = parser.parse_args()
    output = args.output.resolve()
    sample = json.loads((output / "sample.json").read_text(encoding="utf-8"))
    setup = json.loads((output / "workbench-setup.json").read_text(encoding="utf-8"))
    target = output / args.target_name
    target.mkdir(exist_ok=False)
    (target / "corpus").mkdir()
    plan = {
        "post_hoc": True,
        "does_not_read_rankings": True,
        "revision": REVISION,
        "sample_sha256": hashlib.sha256((output / "sample.json").read_bytes()).hexdigest(),
        "method": "NFKC + casefold + Unicode word tokens; exclude shingles containing a 19xx/20xx year or et al; flag a page if it shares at least 3 other distinct contiguous 8-word shingles with its labelled section text",
        "limitations": [
            "section pages are weak labels, not exact answer evidence or figure positions",
            "missed mappings, shared text and PDF extraction differences are possible",
            "unmatched pages cannot be assumed irrelevant",
            "the mapping analysis was added after the document-level experiment began",
            "v2 removes year/et al citation shingles after the initial map produced a false positive on a repeated bibliography",
        ],
    }
    (target / "mapping-plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    with urllib.request.urlopen(TREE, timeout=60) as response:
        tree = json.load(response)
    by_name = {item["path"].rsplit("/", 1)[-1]: item for item in tree if item["type"] == "file"}
    papers = sorted({q["document_id"] for q in sample["queries"]})
    corpora, input_files = {}, {}
    for paper in papers:
        name = paper + ".json"
        entry = by_name[name]
        if entry["size"] > 5_000_000:
            raise ValueError("Source section file exceeds fixed size bound")
        old_path = output / "section-mapping" / "corpus" / name
        if old_path.is_file():
            raw = old_path.read_bytes()
        else:
            request = urllib.request.Request(f"{BASE}/{name}", headers={"User-Agent": "RAG-Evaluation/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                raw = response.read(5_000_001)
        git_hash = hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()
        if len(raw) != entry["size"] or git_hash != entry["oid"]:
            raise ValueError("Source section file does not match pinned repository")
        corpora[paper] = json.loads(raw)
        (target / "corpus" / name).write_bytes(raw)
        input_files[name] = {
            "bytes": len(raw),
            "git_blob_sha1": git_hash,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        print("downloaded section file", paper, flush=True)
    (target / "manifest.json").write_text(json.dumps(input_files, indent=2), encoding="utf-8")
    db = sqlite3.connect(output / "isolated-workbench/research.sqlite")
    mappings = []
    for query in sample["queries"]:
        paper = query["document_id"]
        sections = [
            section for section in corpora[paper]["sections"] if section["section_id"] == query["section_id"]
        ]
        if len(sections) != 1:
            raise ValueError("Question section is missing or ambiguous")
        section = sections[0]
        section_text = section.get("text") or ""
        section_shingles = shingles(section_text)
        pages = db.execute(
            "SELECT page_number,text FROM pdf_pages WHERE project_id=? AND document_id=? ORDER BY page_number",
            (setup["project_id"], setup["document_ids"][paper]),
        ).fetchall()
        overlaps = [
            {"page": n, "shared_distinct_8grams": len(section_shingles & shingles(text))} for n, text in pages
        ]
        matched = [row["page"] for row in overlaps if row["shared_distinct_8grams"] >= 3]
        mappings.append(
            {
                "query_id": query["query_id"],
                "paper_id": paper,
                "source": query["source"],
                "section_id": query["section_id"],
                "section_text_chars": len(section_text),
                "section_image_count": len(section.get("images") or {}),
                "section_table_count": len(section.get("tables") or {}),
                "matched_pages": matched,
                "overlaps": overlaps,
            }
        )
    db.close()
    report = {
        "queries": len(mappings),
        "mapped_questions": sum(bool(row["matched_pages"]) for row in mappings),
        "mappings": mappings,
    }
    with (target / "page-mappings.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "mappings"}), flush=True)


if __name__ == "__main__":
    main()
