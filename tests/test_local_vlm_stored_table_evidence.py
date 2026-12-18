import copy
import hashlib

import pymupdf
import pytest

from scripts.audit_local_vlm_human_tables import audit
from scripts.local_vlm_passages import make_input, resolve_reference
from scripts.local_vlm_table_comparison import numeric_columns
from scripts.local_vlm_table_headers import header_from_page, labelled_table_view, printed_metric_cells
from scripts.local_vlm_table_lines import SCHEMA, extract_table_lines, line_views
from scripts.prepare_local_vlm_human_table_check import annotation_ids, question_contains_answer
from scripts.prepare_local_vlm_wikitable_pairs import aligned, build_table


def stored(text, field):
    return {
        "kind": "chunk",
        "source_id": "T1",
        "document_id": "test-document",
        "title": "仅供测试的存档",
        "text": text,
        field: hashlib.sha256(text.encode()).hexdigest(),
    }


def test_merged_header_names_and_numeric_columns_stay_bound_to_printed_words():
    def cell(text, x, y, width=20):
        return {"text": text, "bbox_pt": [x, y, x + width, y + 20]}

    table = {"table": "Table 1", "cells": [
        [cell("Method", 0, 0), cell("Group\nP R", 20, 0, 40), None, cell("F1", 60, 0)],
        [cell("A", 0, 20), cell("0.5", 20, 20), cell("0.3", 40, 20), cell("0.4", 60, 20)],
        [cell("B", 0, 40), cell("0.6", 20, 40), cell("0.8", 40, 40), cell("0.7", 60, 40)],
    ]}
    words = [(30, 0, 47, 7, "Group"), (25, 10, 30, 17, "P"), (45, 10, 50, 17, "R"), (63, 10, 69, 17, "F1")]
    header = header_from_page(table, words)
    assert header is not None
    table["qualified_header"] = header
    view = labelled_table_view(table)
    assert view["columns"] == [["Group", "P"], ["Group", "R"], ["F1"]]
    assert view["rows"][1] == {"label": "B", "values": ["0.6", "0.8", "0.7"]}
    assert printed_metric_cells(table)[1]["cells"][1] == {"column": ["Group", "R"], "printed_value": "0.8"}
    assert header_from_page(table, words[:2] + words[3:]) is None
    damaged = copy.deepcopy(table)
    damaged["qualified_header"]["columns"][0]["leaf_words"][0]["bbox_pt"] = [45, 10, 50, 17]
    with pytest.raises(ValueError, match="词框"):
        labelled_table_view(damaged)


def test_flat_metric_names_and_values_cannot_jump_an_original_column():
    def c(text, x):
        return {"text": text, "bbox_pt": [x, 0, x + 10, 5]}
    table = {"table": "Table 2", "cells": [
        [c("Method", 0), c("F1", 10), c("P", 20)], [c("A", 0), c("0.72", 10), c("0.81", 20)],
        [c("B", 0), c("0.50", 10), c("0.62", 20)],
    ]}
    assert printed_metric_cells(table)[0]["cells"] == [
        {"column": ["F1"], "printed_value": "0.72"}, {"column": ["P"], "printed_value": "0.81"}]
    moved = copy.deepcopy(table)
    moved["cells"][1][1]["bbox_pt"] = [20, 0, 30, 5]
    assert printed_metric_cells(moved) == []


def test_original_table_offsets_and_duplicate_target_rejection():
    raw = b"Entry\tDistance\r\nNorthport\t105\r\nOld Town\t242\r\nNew Township\t329\r\n"
    table = build_table(raw)
    sample = {"utterance": "What distance is given for Old Town?", "targetValue": "242"}
    assert aligned(sample, table)[2:5] == ("242", "Old Town\t242", 2)
    assert aligned(sample, build_table(raw.replace(b"329", b"242"))) is None
    src = stored(table[0], "table_tsv_sha256")
    _, binding = make_input({"question": "测试", "sources": [src]}, [])
    assert resolve_reference(binding["T1.S3"], {"T1": src})["quote"] == "Old Town\t242"
    src["text"] += "City\t198\r\n"
    with pytest.raises(ValueError, match="指纹"):
        make_input({"question": "测试", "sources": [src]}, [])


def test_full_author_paragraph_is_bound_in_exact_contiguous_parts():
    original = "A stored phrase. " * 130
    src = stored(original, "paragraph_sha256")
    _, binding = make_input({"question": "测试", "sources": [src]}, [])
    quotes = [resolve_reference(v, {"T1": src})["quote"] for v in binding.values()]
    assert len(quotes) == 2 and max(map(len, quotes)) <= 1450
    assert " ".join(" ".join(quotes).split()) == " ".join(original.split())
    with pytest.raises(ValueError, match="指纹"):
        make_input({"question": "测试", "sources": [{**src, "text": original.upper()}]}, [])


def test_unruled_columns_retain_their_page_and_horizontal_positions():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((50, 64), "Table 1: Printed test values", fontsize=9)
        for y in (70, 90, 130):
            page.draw_line((50, y), (250, y))
        for y, row in ((84, ("Entry", "Count")), (105, ("North", "13")), (118, ("South", "26"))):
            page.insert_text((52, y), row[0], fontsize=9)
            page.insert_text((171, y), row[1], fontsize=9)
        tables = extract_table_lines(page)
        assert len(tables) == 1
        meta = {"schema": SCHEMA, "pdf_sha256": "a" * 64, "page_number": 2, "tables": tables}
        src = {"kind": "page_image", "pdf_sha256": "a" * 64, "page_number": 2, "pdf_table_lines": meta}
        compact = line_views(src)[0]["printed_lines"]
        spaced = line_views({**src, "table_line_layout": "aligned-v1"})[0]["printed_lines"]
        assert compact == ["Entry   Count", "North   13", "South   26"]
        assert len({spaced[i].index(word) for i, word in enumerate(("Count", "13", "26"))}) == 1
        with pytest.raises(ValueError, match="原页"):
            line_views({**src, "page_number": 1})
        bad = copy.deepcopy(src)
        bad["pdf_table_lines"]["tables"][0]["word_rows"][0][0]["bbox_pt"][0] = -6
        with pytest.raises(ValueError, match="坐标"):
            line_views(bad)
        page.insert_text((182, 101), "d", fontsize=7, fontname="symb")
        assert not extract_table_lines(page)


def test_unique_annotation_identity_keeps_mixed_references_and_real_refusal():
    q, first = annotation_ids("article", "How many?", "two", "Table1", "Count")
    same_q, second = annotation_ids("article", "How many?", "two labels", "Table1", "Count")
    assert same_q == q and first != second
    assert not question_contains_answer("Which technology is known?", "no")
    assert not question_contains_answer("Does the parameter rise?", "meter")
    assert question_contains_answer("Were there two labels?", "two")
    provenance = {"question_id": q, "raw_question": "How many?", "gold_page": 2, "candidate_pages": [2]}
    rows, preds = [], []
    for sid, answer, hit in ((first, "two", False), (second, "two labels", True)):
        target = {"status": "answerable", "claims": [{"text": answer}]}
        rows.append(
            {
                "id": sid,
                "paper_id": "article",
                "payload": {"question": "How many?"},
                "images": {},
                "target": target,
                "provenance": provenance,
            }
        )
        preds.append(
            {
                "id": sid,
                "question": "How many?",
                "gold": target,
                "post_answer": "two labels",
                "citations": ["P1"],
                "scores": {"visible_claims": True, "visible_grounded": hit},
            }
        )
    assert audit(rows, preds, {})["counts"]["strict_answer_and_source"] == 1
    rows = [
        {
            **rows[0],
            "provenance": {**provenance, "source_answer": "not reported"},
            "target": {"status": "insufficient", "claims": []},
        }
    ]
    preds = [
        {
            **preds[0],
            "gold": rows[0]["target"],
            "scores": {"visible_claims": False},
            "model_output": '{"status":"insufficient","claims":[]}',
        }
    ]
    stats = audit(
        rows, preds, {q: {"decision": "published_reference_says_insufficient", "reference": "not reported"}}
    )
    assert stats["counts"]["insufficient_correctly_refused"] == 1


def test_numeric_column_range_handles_ties_and_rejects_mixed_units():
    rows = [["Team", "Change"], ["First", "1.5%"], ["Second", "3.5%"], ["Third", "3.5%"]]
    result = numeric_columns({"printed_rows": rows})[0]
    assert result["highest"]["rows"] == ["Second", "Third"]
    assert result["max_minus_min"] == "2.0" and result["difference_unit"] == "percentage_points"
    rows[2][1] = "3.5"
    assert not numeric_columns({"printed_rows": rows})
