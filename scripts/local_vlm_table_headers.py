"""把有合并表头的原 PDF 数值表，按原词框绑定到分组列和叶子列。"""

import math
import re
from statistics import median

NUMBER = re.compile(r"[+−-]?(?:\d+(?:\.\d+)?|\.\d+)%?\Z")


def numeric_rows(table):
    head, *rows = table["cells"]
    if not 3 <= len(head) <= 14:
        return []
    selected = [
        row for row in rows
        if len(row) == len(head) and all(row) and "\n" not in row[0]["text"] and
        all(NUMBER.fullmatch(c["text"]) for c in row[1:])
    ]
    if len(selected) != len(rows) or len(selected) < 2 or len({r[0]["text"] for r in selected}) != len(rows):
        return []
    exemplar = selected[0][1:]
    for row in selected[1:]:
        for base, cell in zip(exemplar, row[1:], strict=True):
            if max(abs(base["bbox_pt"][n] - cell["bbox_pt"][n]) for n in (0, 2)) > 1:
                return []
    return selected


def bands(words):
    lines = []
    for word in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        mid = (word[1] + word[3]) / 2
        if not lines or mid - lines[-1][0] > 2:
            lines.append((mid, []))
        lines[-1][1].append(word)
    return [sorted(row, key=lambda w: w[0]) for _, row in lines]


def header_from_page(table, words):
    rows = numeric_rows(table)
    if not rows:
        return None
    bounds = [cell["bbox_pt"] for cell in rows[0][1:]]
    result = [None] * len(bounds)
    mixed = False
    for cell in table["cells"][0][1:]:
        if not cell:
            continue
        x0, y0, x1, y1 = cell["bbox_pt"]
        span = [i for i, b in enumerate(bounds) if x0 <= median((b[0], b[2])) < x1]
        if not span or any(result[i] for i in span):
            return None
        members = [w for w in words if x0 <= (w[0] + w[2]) / 2 < x1 and y0 <= (w[1] + w[3]) / 2 < y1]
        lines = bands(members)
        if not 1 <= len(lines) <= 2 or (len(span) > 1 and len(lines) != 2):
            return None
        flat = "".join(w[4] for line in lines for w in line)
        if flat != "".join(cell["text"].split()) or len(flat) > 100:
            return None
        parent = " ".join(w[4] for w in lines[0]) if len(lines) == 2 else ""
        used = []
        for i in span:
            a, _, b, _ = bounds[i]
            local = [w for w in lines[-1] if a <= (w[0] + w[2]) / 2 < b]
            if not local or any(w[0] < a - 1 or w[2] > b + 1 for w in local):
                return None
            used.extend(local)
            leaf = " ".join(w[4] for w in local)
            result[i] = {"path": [parent, leaf] if parent else [leaf],
                         "header_cell_bbox_pt": cell["bbox_pt"],
                         "leaf_words": [{"text": w[4], "bbox_pt": [round(float(v), 2) for v in w[:4]]} for w in local]}
        if used != lines[-1]:
            return None
        mixed |= len(span) > 1
    if not mixed or any(col is None for col in result):
        return None
    if len({tuple(col["path"]) for col in result}) != len(result):
        return None
    return {"columns": result}


def labelled_table_view(table):
    rows = numeric_rows(table)
    cols = table["qualified_header"]["columns"]
    if not rows or len(cols) != len(rows[0]) - 1:
        raise ValueError("分组表头与已核验的原单元格列数不符")
    paths = []
    for i, col in enumerate(cols):
        parent = next((c for c in table["cells"][0][1:] if c and c["bbox_pt"] == col["header_cell_bbox_pt"]), None)
        if not parent:
            raise ValueError("表头没有对应的原始单元格")
        words = col["leaf_words"]
        path = col["path"]
        if not words or not (1 <= len(path) <= 2) or any(not v for v in path):
            raise ValueError("表头路径或词元缺失")
        leaf = " ".join(w["text"] for w in words)
        printed = parent["text"].splitlines()
        if leaf != path[-1] or "".join(leaf.split()) not in "".join(printed[-1].split()):
            raise ValueError("叶子列名不能定位到印刷表头")
        if len(path) == 2 and "".join(path[0].split()) != "".join(printed[0].split()):
            raise ValueError("分组列名与印刷表头不符")
        a, _, b, _ = rows[0][i + 1]["bbox_pt"]
        x0, y0, x1, y1 = parent["bbox_pt"]
        for word in words:
            x, y, xx, yy = word["bbox_pt"]
            if not (all(math.isfinite(v) for v in (x,y,xx,yy)) and x < xx and y < yy
                    and a - 1 <= x < xx <= b + 1 and x0 <= (x + xx) / 2 < x1 and y0 <= (y + yy) / 2 < y1):
                raise ValueError("印刷叶子词框不在对应数值列和表头单元格内")
        paths.append(path)
    if len({tuple(p) for p in paths}) != len(paths):
        raise ValueError("分组后仍有相同列名")
    return {"table": table["table"], "columns": paths,
            "rows": [{"label": row[0]["text"], "values": [c["text"] for c in row[1:]]} for row in rows]}


def printed_metric_cells(table):
    """只为数值行齐全、原表头可定位的列复写列名与相应的原单元格。"""
    if "qualified_header" in table:
        layout = labelled_table_view(table)
        columns = layout["columns"]
        rows = layout["rows"]
    else:
        header, *body = table["cells"]
        if len(body) < 2:
            return []
        labels = [row[0]["text"] if row and row[0] else "" for row in body]
        if any(not label or len(label) > 65 or "\n" in label for label in labels) or len(set(labels)) != len(labels):
            return []
        indexes = []
        columns = []
        for i, cell in enumerate(header[1:], 1):
            if not cell or not cell["text"].strip() or len(cell["text"]) > 60 or "\n" in cell["text"]:
                continue
            name = cell["text"]
            if sum(bool(c and c["text"] == name) for c in header[1:]) != 1:
                continue
            if any(len(row) <= i or not row[i] or not NUMBER.fullmatch(row[i]["text"]) for row in body):
                continue
            x0, _, x1, _ = cell["bbox_pt"]
            if any(not x0 <= (row[i]["bbox_pt"][0] + row[i]["bbox_pt"][2]) / 2 < x1 for row in body):
                continue
            indexes.append(i)
            columns.append([name])
        if len(columns) < 2:
            return []
        rows = [{"label": label, "values": [row[i]["text"] for i in indexes]}
                for label, row in zip(labels, body, strict=True)]
    return [{"row": row["label"], "cells": [{"column": name, "printed_value": value}
            for name, value in zip(columns, row["values"], strict=True)]} for row in rows]
