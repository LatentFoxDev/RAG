"""从 PDF 原页读取可复核的单系列竖条图标签、刻度和坐标。"""

import math
import re
from itertools import groupby
from statistics import median

SCHEMA = "pdf-vector-bars-v1"
NUMBER = re.compile(r"[−+\-]?(?:\d+(?:[.,]\d+)?|\.\d+)%?\Z")
CAPTION = re.compile(r"^\s*((?:figure|fig\.?|图)\s*[1-9]\d*(?:[.-]\d+)*)\s*[:：.]", re.I)


def rectangles(drawings):
    seen = set()
    for path in drawings:
        rect = path["rect"]
        if (
            path.get("type") not in {"f", "fs"}
            or path.get("fill") is None
            or min(path["fill"]) > 0.96
            or len(path["items"]) != 1
            or path["items"][0][0] != "re"
            or not 2.0 < rect.width < 65
            or not 0.03 < rect.height < 500
        ):
            continue
        key = tuple(round(v, 2) for v in rect)
        if key not in seen:
            yield rect
            seen.add(key)


def bar_groups(rects):
    for _, baseline in groupby(
        sorted(rects, key=lambda r: (round(r.y1), r.width, r.x0)), key=lambda r: round(r.y1)
    ):
        bars = list(baseline)
        for width, same_width in groupby(
            sorted(bars, key=lambda r: round(r.width)), key=lambda r: round(r.width)
        ):
            ordered = sorted(same_width, key=lambda r: r.x0)
            runs = [[]]
            for bar in ordered:
                if runs[-1] and not width * 0.85 <= bar.x0 - runs[-1][-1].x0 <= width * 3.2:
                    runs.append([])
                runs[-1].append(bar)
            for group in runs:
                if (
                    not 3 <= len(group) <= 24
                    or max(r.height for r in group) - min(r.height for r in group) < 3
                ):
                    continue
                gaps = [b.x0 - a.x0 for a, b in zip(group, group[1:])]
                if max(abs(x - median(gaps)) for x in gaps) < max(1.0, median(gaps) * 0.14):
                    yield group


def text_lines(page):
    output = []
    for block in page.get_text("dict", flags=3)["blocks"]:
        for line in block.get("lines", ()):
            content = "".join(s["text"] for s in line["spans"]).strip()
            if content:
                output.append((content, tuple(line["bbox"]), tuple(line["dir"])))
    return output


def categories(group, lines):
    base = median(r.y1 for r in group)
    step = median(b.x0 - a.x0 for a, b in zip(group, group[1:]))
    labels = []
    for bar in group:
        center = (bar.x0 + bar.x1) / 2
        choices = [
            (abs((x0 + x1) / 2 - center) + abs(y0 - base) * 0.1, text)
            for text, (x0, y0, x1, y1), _ in lines
            if 1 <= len(text) <= 48
            and not CAPTION.match(text)
            and -0.5 <= y0 - base <= max(13, step * 0.52)
            and abs((x0 + x1) / 2 - center) < step * 0.44
            and y1 - y0 <= 52
        ]
        choices.sort()
        if not choices or (len(choices) > 1 and choices[1][0] - choices[0][0] < 2):
            return []
        labels.append(choices[0][1])
    return labels if len(set(labels)) == len(group) else []


def axis_ticks(group, lines):
    left = group[0].x0
    floor = median(r.y1 for r in group)
    tallest = max(r.height for r in group)
    options = []
    for text, (x0, y0, x1, y1), direction in lines:
        y = (y1 + y0) / 2
        if not NUMBER.fullmatch(text) or abs(direction[1]) > 0.15 or not 0 <= left - x1 <= 48:
            continue
        if floor - 1.6 * tallest <= y <= floor + 4:
            val = float(text.replace("−", "-").replace(",", "").rstrip("%"))
            if math.isfinite(val):
                options.append((x1, y, val, text))
    for seed, _, _, _ in sorted(options, reverse=True):
        ticks = sorted((t for t in options if abs(t[0] - seed) < 2), key=lambda t: t[1])
        if (
            len(ticks) < 3
            or len({t[1] for t in ticks}) != len(ticks)
            or len({t[2] for t in ticks}) != len(ticks)
        ):
            continue
        if max(t[1] for t in ticks) - min(t[1] for t in ticks) < 0.50 * tallest:
            continue
        slopes = [(b[2] - a[2]) / (b[1] - a[1]) for a, b in zip(ticks, ticks[1:])]
        slope = median(slopes)
        if slope >= 0 or any(abs(v / slope - 1) > 0.055 for v in slopes):
            continue
        return ticks
    return []


def combined_series(group, rects, drawings):
    """排除同一横轴位置上叠放了其他色块，或存在第二条曲线的图。"""
    members = {tuple(rect) for rect in group}
    for other in rects:
        if tuple(other) in members:
            continue
        for bar in group:
            overlap = min(bar.x1, other.x1) - max(bar.x0, other.x0)
            if (
                overlap >= 0.78 * bar.width
                and abs(other.width - bar.width) < 0.25 * bar.width
                and (abs(other.y1 - bar.y0) < 1.9 or abs(other.y0 - bar.y1) < 1.9)
            ):
                return True
    left, right = group[0].x0, group[-1].x1
    top, bottom = min(b.y0 for b in group), group[0].y1
    for path in drawings:
        bounds = path["rect"]
        if path["type"] not in ("s", "fs") or bounds.width < (right - left) * 0.45 or bounds.height < 2:
            continue
        if bounds.x1 < left or bounds.x0 > right or bounds.y1 < top or bounds.y0 > bottom:
            continue
        sloping = [
            item
            for item in path["items"]
            if item[0] == "l" and abs(item[2].x - item[1].x) > 1 and abs(item[2].y - item[1].y) > 1
        ]
        if len(sloping) >= 2:
            return True
    return False


def extract_charts(page):
    draws = page.get_drawings()
    if not 3 <= len(draws) <= 3500:
        return []
    lines = text_lines(page)
    results = []
    rects = list(rectangles(draws))
    for group in bar_groups(rects):
        if combined_series(group, rects, draws):
            continue
        labels = categories(group, lines)
        ticks = axis_ticks(group, lines)
        if not labels or not ticks:
            continue
        left, right = group[0].x0, group[-1].x1
        top, floor = min(r.y0 for r in group), median(r.y1 for r in group)
        center = (left + right) / 2
        captions = [
            (y0, match[1])
            for text, (x0, y0, x1, _), _ in lines
            if (match := CAPTION.match(text))
            and floor + 3 < y0 < floor + 115
            and (
                x0 - 24 <= center <= x1 + 48
                or (left - x0 < max(52, 0.26 * (right - left)) and x1 >= left - 12)
            )
            and x0 <= left + 20
        ]
        if not captions:
            continue
        cap = min(captions)[1]
        axes = [
            (abs((y0 + y1) / 2 - (top + floor) / 2), text)
            for text, (x0, y0, x1, y1), direction in lines
            if abs(direction[1]) > 0.8
            and 0 < left - x1 < 60
            and top - 10 < (y0 + y1) / 2 < floor + 10
            and len(text) <= 64
        ]
        result = {
            "figure": cap,
            "bounds_pt": [round(float(v), 2) for v in (left, top, right, floor)],
            "ticks": [{"text": t[3], "center_y_pt": round(t[1], 2)} for t in ticks],
            "bars": [
                {"label": name, "bbox_pt": [round(float(v), 2) for v in r], "height_pt": round(r.height, 2)}
                for name, r in zip(labels, group, strict=True)
            ],
        }
        if axes:
            result["axis_label"] = min(axes)[1]
        results.append(result)
    # Multiple groups or panels sharing a caption are outside this extractor's single-series scope.
    return [
        result for result in results if sum(other["figure"] == result["figure"] for other in results) == 1
    ]


def chart_views(source):
    stored = source["pdf_vector_charts"]
    if (
        source["kind"] != "page_image"
        or stored["schema"] != SCHEMA
        or stored["pdf_sha256"] != source["pdf_sha256"]
        or stored["page_number"] != source["page_number"]
    ):
        raise ValueError("柱形几何与该 PDF 原页不符")
    views = []
    for chart in stored["charts"]:
        bars = chart["bars"]
        if not 3 <= len(bars) <= 24 or len({b["label"] for b in bars}) != len(bars):
            raise ValueError("柱形标签或数量无效")
        for b in bars:
            x0, y0, x1, y1 = b["bbox_pt"]
            if not all(math.isfinite(x) for x in (x0, y0, x1, y1, b["height_pt"])) or not (
                x0 < x1 and y0 < y1
            ):
                raise ValueError("柱形坐标无效")
            if abs((y1 - y0) - b["height_pt"]) > 0.025:
                raise ValueError("柱形高度与原坐标不符")
        heights = [b["height_pt"] for b in bars]
        tolerance = max(1.0, (max(heights) - min(heights)) * 0.01)
        views.append(
            {
                "figure": chart["figure"],
                "vertical_axis": chart.get("axis_label", ""),
                "printed_ticks": [t["text"] for t in reversed(chart["ticks"])],
                "bar_heights_pdf_pt": [[b["label"], b["height_pt"]] for b in bars],
                "tallest_labels": [b["label"] for b in bars if max(heights) - b["height_pt"] <= tolerance],
                "shortest_labels": [b["label"] for b in bars if b["height_pt"] - min(heights) <= tolerance],
            }
        )
    return views
