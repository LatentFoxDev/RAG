"""Section-aware evidence groups and sentence-level search over exact source text."""

from __future__ import annotations

import re

from .documents import _SECTION

GROUP_TARGET = 360
GROUP_LIMIT = 450
SENTENCE_LIMIT = 72

# This inexpensive, language-neutral budget estimates size without loading a model at import.
_UNIT = re.compile(
    r"[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]|[^\W\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]{1,6}|[^\s]"
)
_PARAGRAPH_BREAK = re.compile(r"\n(?:[ \t]*\n)+")
_INDENTED_PARAGRAPH = re.compile(r"(?<=[.!?。！？])\n[ \t]{2,}(?=\S)")
_SENTENCE_END = re.compile(r"[。！？]+[”’」』】)\]]*|[.!?]+[\"”’'»\])}]*?(?=\s|$)|\n(?:[ \t]*\n)+")
_ABBREVIATION = re.compile(
    r"(?:\b(?:figs?|eqs?|refs?|secs?|vols?|dr|mr|ms|prof|no|vs|al|etc)|\b(?:[a-z]\.)+[a-z]|\b[A-Z])\.$", re.I
)
_MARKDOWN = re.compile(r"^\s*(#{1,6})[ \t]+(.+?)\s*#*\s*$")
_NUMBERED = re.compile(
    r"^(?P<number>[A-Z]|(?:[1-9]|1[0-5])(?:[.．]\d{1,2}){0,3})[.．、]?"
    r"(?:[ \t]+|(?=[\u3400-\u9fff]))(?P<title>[^\W\d_].*)$"
)
_CHINESE_HEADING = re.compile(
    r"^(?:第[一二三四五六七八九十百\d]+[章节篇]|[一二三四五六七八九十]+[、．])\s*\S"
)
_ACADEMIC_HEADING = re.compile(
    r"(?:abstract|introduction|background|related work|methods?|methodology|materials and methods|"
    r"experimental (?:setup|results)|experiment(?:s|al evaluation)?|evaluation|results(?: and discussion)?|"
    r"discussion|conclusions?|limitations?|references|acknowledg(?:e)?ments?|appendix(?: [a-z0-9]+)?|"
    r"摘要|引言|绪论|背景|相关工作|数据与方法|材料与方法|方法|实验(?:设计|设置|结果)?|消融实验|"
    r"数据集|评估指标|结果(?:与讨论)?|"
    r"讨论|结论|局限性|参考文献|致谢|附录)",
    re.I,
)


def _trim(text, start, end):
    span = text[start:end]
    return start + len(span) - len(span.lstrip()), start + len(span.rstrip())


def _bounded_spans(text, start, end, limit):
    first = start
    for index, unit in enumerate(_UNIT.finditer(text, start, end)):
        if index and index % limit == 0:
            left, right = _trim(text, first, unit.start())
            if left < right:
                yield left, right
            first = unit.start()
    left, right = _trim(text, first, end)
    if left < right:
        yield left, right


def _sentences(text, start, end):
    first = start
    for match in _SENTENCE_END.finditer(text, start, end):
        if match[0] == "." and _ABBREVIATION.search(text[max(first, match.end() - 24) : match.end()]):
            continue
        left, right = _trim(text, first, match.end())
        if left < right:
            yield left, right
        first = match.end()
    left, right = _trim(text, first, end)
    if left < right:
        yield left, right


def _paragraphs(text, start, end, pdf, layout_breaks):
    first = start
    # PDF line wraps continue a paragraph. A blank line or a clearly indented new line ends it.
    breaks = [match.span() for match in _PARAGRAPH_BREAK.finditer(text, start, end)]
    if pdf:
        breaks.extend(match.span() for match in _INDENTED_PARAGRAPH.finditer(text, start, end))
        breaks.extend((position, position) for position in layout_breaks if start < position < end)
    for boundary, following in sorted(breaks):
        if boundary < first:
            continue
        left, right = _trim(text, first, boundary)
        if left < right:
            yield left, right
        first = following
    left, right = _trim(text, first, end)
    if left < right:
        yield left, right


def _heading(line, kind):
    if kind == "text" and (match := _MARKDOWN.fullmatch(line)):
        return len(match[1]), match[2].strip()
    if kind != "pdf" or len(line) > 85 or line.endswith((".", "。", "!", "?", "！", "？", ",", "，")):
        return None
    if _ACADEMIC_HEADING.fullmatch(line):
        return 1, line
    if match := _NUMBERED.fullmatch(line):
        name = match["title"]
        if len(name.split()) <= 9 and (name[0].isupper() or _ACADEMIC_HEADING.fullmatch(name)):
            prefix = match["number"]
            return 1 + prefix.count(".") + prefix.count("．"), line
    if _CHINESE_HEADING.match(line):
        return 1, line
    return None


def _group_paragraphs(text, paragraphs):
    first = last = None
    size = 0
    for start, end in paragraphs:
        units = sum(1 for _ in _UNIT.finditer(text, start, end))
        if first is not None and size + units > GROUP_TARGET:
            yield first, last
            first = None
        if units > GROUP_LIMIT:
            sentences = (
                part
                for a, b in _sentences(text, start, end)
                for part in _bounded_spans(text, a, b, GROUP_LIMIT)
            )
            yield from _group_paragraphs(text, sentences)
            continue
        if first is None:
            first, size = start, 0
        last, size = end, size + units
    if first is not None:
        yield first, last


def section_chunks(text: str, kind: str, metadata: dict) -> list[dict]:
    """Group nearby paragraphs on the same page and under the same heading."""
    markers = (
        list(_SECTION.finditer(text))
        if metadata.get("locator_type") in {"page", "paragraph_or_table"}
        else []
    )
    ranges = [
        (marker["label"], marker.end(), markers[i + 1].start() if i + 1 < len(markers) else len(text))
        for i, marker in enumerate(markers)
    ]
    if not ranges or markers[0].start():
        ranges.insert(0, ("正文", 0, markers[0].start() if markers else len(text)))
    outline = metadata.get("headings", {})
    paragraph_starts = metadata.get("paragraph_starts", {})
    blocks, path = [], []

    def emit(label, start, end, layout_breaks):
        for left, right in _group_paragraphs(
            text, _paragraphs(text, start, end, kind == "pdf", layout_breaks)
        ):
            blocks.append(
                {
                    "text": text[left:right],
                    "locator": f"{label} · 字符 {left + 1}–{right}",
                    "section_path": [title for _, title in path],
                }
            )

    for label, start, end in ranges:
        cursor = start
        # The stored page text begins immediately after the page marker and its newline.
        layout_breaks = [start + 1 + position for position in paragraph_starts.get(label, ())]
        for match in re.finditer(r"[^\n]+", text[start:end]):
            line = match[0].strip()
            heading = outline.get(label, {}).get(" ".join(line.split())) or _heading(line, kind)
            if not heading:
                continue
            emit(label, cursor, start + match.start(), layout_breaks)
            level, title = heading
            while path and path[-1][0] >= level:
                path.pop()
            path.append((level, title))
            cursor = start + match.end()
        emit(label, cursor, end, layout_breaks)
    if not blocks:
        path.clear()
        for label, start, end in ranges:
            emit(label, start, end, ())
    return blocks


def search_sentences(chunks):
    """Return independently scored sentences and their stored paragraph groups."""
    candidates, parents = [], {}
    for chunk in chunks:
        text = chunk["text"]
        heading = " > ".join(reversed(chunk.get("section_path", ())[-2:]))
        prefix_limit = 20
        # Keep the most specific heading when the document title is long.
        title = " > ".join(part for part in (heading, chunk["title"]) if part)
        title = next((title[a:b] for a, b in _bounded_spans(title, 0, len(title), prefix_limit)), "")
        spans = (
            part
            for a, b in _sentences(text, 0, len(text))
            for part in _bounded_spans(text, a, b, SENTENCE_LIMIT - prefix_limit)
        )
        for start, end in spans:
            # Stored IDs end in a numeric block index, distinct from this transient suffix.
            candidate_id = f"{chunk['id']}:s{start}"
            candidates.append(
                {
                    "id": candidate_id,
                    "document_id": chunk["document_id"],
                    "title": title,
                    "locator": chunk["locator"],
                    "text": text[start:end],
                }
            )
            parents[candidate_id] = (chunk, start, end)
    return candidates, parents


def expand_sentence_hits(results, parents, limit):
    """Keep the best hit per paragraph group and return the exact persisted evidence."""
    expanded, seen = [], set()
    for result in results:
        if entry := parents.get(result["id"]):
            parent, start, end = entry
            result = {
                **result,
                **parent,
                "matched_sentence": parent["text"][start:end],
                "match_span": [start, end],
            }
        if result["id"] in seen:
            continue
        seen.add(result["id"])
        expanded.append(result)
        if len(expanded) == limit:
            break
    return expanded
