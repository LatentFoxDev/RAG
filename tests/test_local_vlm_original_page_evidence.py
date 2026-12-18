import random

import pymupdf
import pytest

from scripts.local_vlm_passages import make_input, review_reference_ids
from scripts.local_vlm_pdf_tables import extract_tables, numeric_lookups, table_views
from scripts.local_vlm_vector_charts import extract_charts
from scripts.prepare_local_vlm_bar_exercises import authored_pdf
from scripts.prepare_local_vlm_caption_focus import unique_source


def test_real_pdf_cell_coordinates_and_numeric_lookup_round_trip():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 75), "Table 2: Test readings")
        for x in (50, 145, 240):
            page.draw_line((x, 85), (x, 151))
        for y in (85, 107, 129, 151):
            page.draw_line((50, y), (240, y))
        for row, texts in enumerate((("Method", "Samples"), ("First", "12"), ("Second", "19"))):
            for col, value in enumerate(texts):
                page.insert_text((55 + 95 * col, 100 + 22 * row), value)
        # Re-open persisted PDF bytes so extraction sees the same representation as a training page.
        original = pdf.tobytes()
    with pymupdf.open(stream=original, filetype="pdf") as reread:
        (table,) = extract_tables(reread[0])
    assert table["table"] == "Table 2"
    assert [(a, b, v) for a, b, v, _ in numeric_lookups(table)] == [
        ("First", "Samples", "12"),
        ("Second", "Samples", "19"),
    ]
    meta = {"schema": "pdf-ruled-tables-v1", "pdf_sha256": "a" * 64, "page_number": 2, "tables": [table]}
    s = {"kind": "page_image", "pdf_sha256": "a" * 64, "page_number": 2, "pdf_tables": meta}
    assert table_views(s)[0]["printed_rows"][2] == ["Second", "19"]
    with pytest.raises(ValueError):
        table_views({**s, "page_number": 3})
    table["cells"][0][1] = None
    assert list(numeric_lookups(table)) == []


def test_stacked_original_chart_excluded_from_single_series_measurements():
    original, _ = authored_pdf(random.Random(112), 0)
    with pymupdf.open(stream=original, filetype="pdf") as doc:
        page = doc[0]
        (chart,) = extract_charts(page)
        x0, y0, x1, _ = chart["bars"][1]["bbox_pt"]
        page.draw_rect((x0, y0 - 8, x1, y0), color=None, fill=(0.8, 0.1, 0.1))
        assert extract_charts(page) == []


def test_named_page_focus_requires_unique_unambiguous_original_caption():
    pdf = "b" * 64
    sources = [
        {"kind": "page_image", "pdf_sha256": pdf, "page_number": i, "source_id": f"P{i}"} for i in (1, 2)
    ]
    index = {(pdf, 1): {"captions": {"figure 7": {}}}, (pdf, 2): {"captions": {}}}
    q = {"question": "Which group is highest in Figure 7?", "sources": sources}
    assert unique_source(q, index) == "P1"
    assert unique_source(q, {(pdf, 1): index[pdf, 1]}) is None
    assert unique_source(q, {(pdf, 1): index[pdf, 1], (pdf, 2): index[pdf, 1]}) is None
    for question in ("Compare Figure 7 to the text.", "Use Figures 7 and 8.", "Use Figure 7b."):
        assert unique_source({**q, "question": question}, index) is None


def test_review_only_reads_cited_and_immediately_adjacent_original_passages():
    texts = [
        "This is stored number one.",
        "This is stored number two.",
        "This is stored number three.",
        "This is stored number four.",
        "This is stored number five.",
    ]
    source = {
        "kind": "chunk",
        "source_id": "T1",
        "document_id": "mock-paper",
        "title": "测试",
        "text": " ".join(texts),
    }
    question = {
        "question": "第三个句子是什么？",
        "sources": [source],
        "answer_claims": [{"claim_index": 0, "text": "Three", "source_ids": ["T1"]}],
    }
    refs = review_reference_ids(
        question, [], [{"text": "Three", "references": [{"source_id": "T1", "quote": texts[2]}]}]
    )
    assert refs == [["T1.S3"]]
    scoped, bindings = make_input({**question, "cited_review": refs}, [])
    assert [p["text"] for p in scoped["sources"][0]["passages"]] == texts[1:4]
    assert scoped["answer_claims"][0]["cited_evidence_ids"] == ["T1.S3"]
    assert len(bindings) == len(make_input(question, [])[0]["sources"][0]["passages"]) == 5
    with pytest.raises(ValueError):
        make_input({**question, "cited_review": [["T9.S1"]]}, [])
