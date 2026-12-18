"""从有边线的 PDF 表格中提取有真实字词与单元格框支持的文字矩阵。"""

import math
import re
from collections import Counter

from scripts.local_vlm_vector_charts import text_lines

SCHEMA = "pdf-ruled-tables-v1"
CAPTION = re.compile(r"^\s*((?:table|表)\s*[1-9]\d*(?:[.-]\d+)*)\s*[:：.]", re.I)


def caption_for(bounds, lines):
    x0, y0, x1, y1 = bounds
    choices = []
    for text, (cx0, cy0, cx1, cy1), _ in lines:
        match = CAPTION.match(text)
        if not match or cx0 > x1 - 6 or cx1 < x0 - 12 or not (x0 - 85 < cx0 < x1 - 12):
            continue
        if cy1 <= y0 + 2:
            gap = max(0, y0 - cy1)
        elif cy0 >= y1 - 2:
            gap = max(0, cy0 - y1)
        else:
            continue
        if gap <= 85:
            choices.append((gap, match[1]))
    choices.sort()
    if not choices or (len(choices) > 1 and choices[1][0] - choices[0][0] < 10):
        return None
    return choices[0][1]


def word_key(text):
    return "".join(text.split())


def verified_cells(table, words):
    predicted = table.extract()
    if (
        not 3 <= table.row_count <= 32
        or not 2 <= table.col_count <= 14
        or table.row_count * table.col_count > 220
    ):
        return []
    records = []
    filled = 0
    bad = 0
    for row, texts in zip(table.rows, predicted, strict=True):
        cells = []
        for area, text in zip(row.cells, texts, strict=True):
            if not area or not text or not text.strip():
                cells.append(None)
                continue
            filled += 1
            x0, y0, x1, y1 = area
            members = [
                w
                for w in words
                if x0 - 0.1 <= (w[0] + w[2]) / 2 < x1 + 0.1 and y0 - 0.1 <= (w[1] + w[3]) / 2 < y1 + 0.1
            ]
            layouts = (
                sorted(members, key=lambda w: (w[5], w[6], w[7])),
                sorted(members, key=lambda w: (round((w[1] + w[3]) / 4), w[0])),
            )
            if (
                "\ufffd" in text
                or len(text) > 150
                or not any(word_key(text) == word_key("".join(w[4] for w in seq)) for seq in layouts)
            ):
                cells.append(None)
                bad += 1
                continue
            cells.append({"text": text, "bbox_pt": [round(float(v), 2) for v in area]})
        records.append(cells)
    if filled < 5 or filled < table.row_count * table.col_count * 0.50 or bad > filled * 0.08:
        return []
    return records


def numeric_lookups(table):
    """单层唯一行列标题下的单个印刷数值。跨列、多行和复合数值留给读者看原图。"""
    matrix = [[cell["text"] if cell else None for cell in row] for row in table["cells"]]
    headers = matrix[0]
    labels = [r[0] for r in matrix[1:]]
    for group in (headers, labels):
        if any(not x or len(x) > 50 or "\n" in x or "\ufffd" in x for x in group):
            return
        if len(set(group)) != len(group):
            return
    for y, line in enumerate(matrix[1:], 1):
        for x, value in enumerate(line[1:], 1):
            if value and re.fullmatch(r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)%?", value):
                yield labels[y - 1], headers[x], value, table["cells"][y][x]["bbox_pt"]


def extract_tables(page):
    lines = text_lines(page)
    if not any(CAPTION.match(t) for t, _, _ in lines):
        return []
    candidates = page.find_tables(strategy="lines_strict").tables
    labels = [caption_for(t.bbox, lines) for t in candidates]
    counts = Counter(labels)
    words = page.get_text("words", sort=False)
    result = []
    for table, label in zip(candidates, labels, strict=True):
        if not label or counts[label] != 1:
            continue
        if cells := verified_cells(table, words):
            result.append(
                {"table": label, "bounds_pt": [round(float(v), 2) for v in table.bbox], "cells": cells}
            )
    return result


def table_views(source):
    meta = source["pdf_tables"]
    if (
        source["kind"] != "page_image"
        or meta["schema"] != SCHEMA
        or meta["pdf_sha256"] != source["pdf_sha256"]
        or meta["page_number"] != source["page_number"]
    ):
        raise ValueError("单元格内容与来源原页不一致")
    result = []
    for table in meta["tables"]:
        matrix = []
        for row in table["cells"]:
            projected = []
            for cell in row:
                if cell is None:
                    projected.append(None)
                    continue
                x0, y0, x1, y1 = cell["bbox_pt"]
                if (
                    not all(math.isfinite(v) for v in (x0, y0, x1, y1))
                    or not x0 < x1
                    or not y0 < y1
                    or not cell["text"]
                ):
                    raise ValueError("表格单元缺少原始字词或坐标")
                projected.append(cell["text"])
            matrix.append(projected)
        if "qualified_header" in table:
            from scripts.local_vlm_table_headers import labelled_table_view

            result.append(labelled_table_view(table))
        else:
            result.append({"table": table["table"], "printed_rows": matrix})
        if table.get("repeat_metric_names") is True:
            from scripts.local_vlm_table_headers import printed_metric_cells

            if cells := printed_metric_cells(table):
                result[-1]["printed_metric_cells"] = cells
    return result
