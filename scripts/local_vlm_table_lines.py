"""从印刷表注和横线界定的 PDF 原页区域读取各行，保存字词和坐标。"""

import math
import re
from collections import defaultdict
from itertools import combinations
from statistics import median

from scripts.local_vlm_pdf_tables import CAPTION, caption_for
from scripts.local_vlm_vector_charts import text_lines

LEGACY_SCHEMA = "pdf-horizontal-table-lines-v1"
SCHEMA = "pdf-horizontal-table-lines-v2"
OTHER_CAPTION = re.compile(r"^\s*(?:table|figure|fig\.?|表|图)\s*\d+\s*[:：.]", re.I)
MATH_FONTS = re.compile(r"CMMI|CMSY|CMEX|Math|Symbol|STIX", re.I)


def horizontal_rules(page):
    seen = set()
    for path in page.get_drawings():
        for element in path["items"]:
            if element[0] == "l":
                a, b = element[1:3]
                if abs(a.y - b.y) > 0.6 or path.get("width", 0) and path["width"] > 2.5:
                    continue
                x0, x1, y = min(a.x, b.x), max(a.x, b.x), (a.y + b.y) / 2
                color = path.get("color")
            elif element[0] == "re":
                rect = element[1]
                if rect.height > 2.1:
                    continue
                x0, x1, y = rect.x0, rect.x1, (rect.y0 + rect.y1) / 2
                color = path.get("fill") or path.get("color")
            else:
                continue
            if color is None or min(color) > 0.85 or x1 - x0 < 75:
                continue
            seen.add(tuple(round(v, 2) for v in (x0, x1, y)))
    return sorted(seen)


def word_rows(words, bounds):
    x0, y0, x1, y1 = bounds
    content = sorted(
        (w for w in words if x0 - 1 <= w[0] and w[2] <= x1 + 1 and y0 < (w[1] + w[3]) / 2 < y1),
        key=lambda w: ((w[1] + w[3]) / 2, w[0]),
    )
    grouped = []
    for w in content:
        cy = (w[1] + w[3]) / 2
        if not grouped or cy - grouped[-1][0] > 2.5:
            grouped.append((cy, []))
        grouped[-1][1].append(w)
    if not 3 <= len(grouped) <= 32:
        return []
    result, spaced = [], 0
    for _, values in grouped:
        line = sorted(values, key=lambda w: w[0])
        if len(line) > 45 or any(not w[4].strip() or "\ufffd" in w[4] for w in line):
            return []
        gaps = [b[0] - a[2] for a, b in zip(line, line[1:])]
        spaced += int(bool(gaps) and max(gaps) >= 8)
        if any(g < -2 for g in gaps):
            return []
        result.append([{"text": w[4], "bbox_pt": [round(float(v), 2) for v in w[:4]]} for w in line])
    if spaced < max(2, len(result) * 0.35) or sum(len(w["text"]) for row in result for w in row) > 2400:
        return []
    return result


def math_positions(page):
    for block in page.get_text("dict", flags=3)["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                if span["text"].strip() and (span["flags"] & 1 or MATH_FONTS.search(span["font"])):
                    x0, y0, x1, y1 = span["bbox"]
                    yield (x0 + x1) / 2, (y0 + y1) / 2


def extract_table_lines(page, *, preserve_math=True):
    lines = text_lines(page)
    if not any(CAPTION.match(t) for t, _, _ in lines):
        return []
    groups = []
    for x0, x1, y in horizontal_rules(page):
        group = next((g for g in groups if abs(g[0] - x0) <= 2.5 and abs(g[1] - x1) <= 2.5), None)
        if group is None:
            group = (x0, x1, [])
            groups.append(group)
        group[2].append(y)
    words = page.get_text("words", sort=False)
    candidates = defaultdict(list)
    for x0, x1, ordinates in groups:
        ys = []
        for y in sorted(ordinates):
            if not ys or y - ys[-1] > 2:
                ys.append(y)
        if not 3 <= len(ys) <= 60:
            continue
        for lo, hi in combinations(range(len(ys)), 2):
            if hi - lo < 2 or not 19 <= ys[hi] - ys[lo] <= 310:
                continue
            if max(b - a for a, b in zip(ys[lo:hi], ys[lo + 1 : hi + 1], strict=True)) > 120:
                continue
            bounds = [x0, ys[lo], x1, ys[hi]]
            if not (label := caption_for(bounds, lines)):
                continue
            if any(
                OTHER_CAPTION.match(t) and x0 - 3 <= p[0] < x1 - 8 and ys[lo] < (p[1] + p[3]) / 2 < ys[hi]
                for t, p, _ in lines
            ):
                continue
            if rows := word_rows(words, bounds):
                candidates[label.casefold()].append(
                    {"table": label, "bounds_pt": bounds, "rule_y_pt": ys[lo : hi + 1], "word_rows": rows}
                )
    kept = []
    math = list(math_positions(page)) if preserve_math else []
    for choices in candidates.values():
        largest = max(choices, key=lambda x: sum(map(len, x["word_rows"])))
        x0, y0, x1, y1 = largest["bounds_pt"]
        if any(x0 <= x <= x1 and y0 <= y <= y1 for x, y in math):
            continue
        if all(
            x0 - 3 <= t["bounds_pt"][0]
            and t["bounds_pt"][2] <= x1 + 3
            and y0 - 3 <= t["bounds_pt"][1]
            and t["bounds_pt"][3] <= y1 + 3
            for t in choices
        ):
            kept.append(largest)
    return kept


def line_views(source):
    meta = source["pdf_table_lines"]
    layout = source.get("table_line_layout", "compact")
    if layout not in ("compact", "aligned-v1"):
        raise ValueError("未知的表内原行展示方式")
    if (
        source["kind"] != "page_image"
        or meta["schema"] not in (SCHEMA, LEGACY_SCHEMA)
        or meta["pdf_sha256"] != source["pdf_sha256"]
        or meta["page_number"] != source["page_number"]
    ):
        raise ValueError("表内原行没有绑定到相同的原页")
    result = []
    for table in meta["tables"]:
        x0, y0, x1, y1 = table["bounds_pt"]
        ys = table["rule_y_pt"]
        if not (len(ys) >= 3 and ys == sorted(set(ys)) and ys[0] == y0 and ys[-1] == y1 and x0 < x1):
            raise ValueError("表内原行缺少相符的印刷横线")
        rendered, last_y = [], float("-inf")
        for row in table["word_rows"]:
            if not row:
                raise ValueError("表内原行为空")
            text = ""
            centers = []
            previous = None
            for word in row:
                left, top, right, bottom = word["bbox_pt"]
                cy = (top + bottom) / 2
                if not (
                    all(math.isfinite(v) for v in (left, top, right, bottom))
                    and left < right
                    and top < bottom
                    and x0 - 1.01 <= left
                    and right <= x1 + 1.01
                    and y0 < cy < y1
                    and word["text"].strip()
                    and (previous is None or left >= previous - 2.01)
                ):
                    raise ValueError("表内字词与绑定的原页坐标不符")
                if layout == "aligned-v1":
                    unit = max(2.4, (x1 - x0) / 106)
                    start = max(len(text) + int(previous is not None), round((left - x0) / unit))
                    text = text.ljust(start)
                elif previous is not None:
                    text += "   " if left - previous >= 8 else " "
                text += word["text"]
                previous = right
                centers.append(cy)
            center = median(centers)
            if max(centers) - min(centers) > 2.52 or center <= last_y:
                raise ValueError("表内字词的纵向次序不一致")
            rendered.append(text)
            last_y = center
        result.append({"table": table["table"], "printed_lines": rendered})
    return result
