"""离线试验的证据排序与原文选取。"""

import json
import re

from research_agent.evidence import normalize
from research_agent.llm import compact_evidence, structured_prompt
from research_agent.retrieval import rank_chunks
from research_agent.schemas import VisualAnswerOutput, VisualAnswerReviewOutput

EVIDENCE_FIRST = "evidence-first"
VISUAL_REFERENCE = re.compile(
    r"(?<![a-z])(?P<label>fig(?:ure)?\.?|table|图|表)\s*(?P<number>[1-9]\d*(?:[.-]\d+)*)(?!\d)",
    re.IGNORECASE,
)
VISUAL_COMPARISON = re.compile(r"\b(?:compar\w+|contrast\w*|versus)\b|比较|对照|对比|结合", re.I)
SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+")
WORD_START = re.compile(r"\S+")
WINDOW_LIMIT = 400


def named_visual_source(question, sources, image_ids, *, allow_flat_caption=False):
    """Return the unique local source with a stored caption matching a single named figure or table."""
    if not image_ids or VISUAL_COMPARISON.search(question):
        return None
    references = {
        (
            "figure" if match["label"].lower().startswith("fig") or match["label"] == "图" else "table",
            match["number"],
        )
        for match in VISUAL_REFERENCE.finditer(question)
    }
    if len(references) != 1:
        return None
    family, number = next(iter(references))
    label = r"(?:fig(?:ure)?\.?|图)" if family == "figure" else r"(?:table|表)"
    caption = re.compile(rf"^[ \t]*{label}\s*{re.escape(number)}[ \t]*(?:[:：]|\.[ \t])", re.I | re.M)
    flat = (
        re.compile(rf"(?<!\w){label}\s*{re.escape(number)}[ \t]*[:：]", re.I) if allow_flat_caption else None
    )
    matches = []
    for source in sources:
        source_id = source["source_id"]
        if source_id not in image_ids:
            continue
        passages = [
            source.get("text", ""),
            *(excerpt["quote"] for excerpt in source.get("text_evidence", ())),
        ]
        if any(caption.search(passage) or (flat and flat.search(passage)) for passage in passages):
            matches.append(source_id)
    return matches[0] if len(matches) == 1 else None


def sentence_windows(text):
    text = normalize(text)
    if len(text) <= WINDOW_LIMIT:
        return [text] if text else []
    starts = [0, *(match.end() for match in SENTENCE_END.finditer(text))]
    ends = [*starts[1:], len(text)]
    spans = []
    for index, (start, end) in enumerate(zip(starts, ends, strict=True)):
        sentence = text[start:end].strip()
        if len(sentence) > WINDOW_LIMIT:
            words = list(WORD_START.finditer(sentence))
            for first in range(0, len(words), 18):
                left = words[first].start()
                right = min(left + WINDOW_LIMIT, len(sentence))
                if right < len(sentence) and (space := sentence.rfind(" ", left, right)) > left:
                    right = space
                spans.append(sentence[left:right])
        else:
            spans.append(sentence)
            if index + 1 < len(ends) and ends[index + 1] - start <= WINDOW_LIMIT:
                spans.append(text[start : ends[index + 1]].strip())
    return list(dict.fromkeys(span for span in spans if len(span) >= 8))


def choose_windows(question, source, top):
    original = [source.get("text", ""), *(part["quote"] for part in source.get("text_evidence", []))]
    options = list(dict.fromkeys(window for passage in original for window in sentence_windows(passage)))
    if len(options) <= top:
        return options
    indexed = [
        {
            "id": str(index),
            "document_id": source.get("document_id", ""),
            "locator": str(index),
            "title": "",
            "text": text,
        }
        for index, text in enumerate(options)
    ]
    ranked = rank_chunks(question, indexed, limit=top)
    chosen = [int(candidate["id"]) for candidate in ranked] or list(range(top))
    return [options[index] for index in sorted(chosen)]


def prioritized_excerpts(question, source):
    evidence = source.get("text_evidence", ())
    candidates = [(part.get("matched_sentence"), part["quote"]) for part in evidence]
    candidates.append((source.get("matched_sentence"), source.get("text", "")))
    snippets = []
    for match, passage in candidates:
        if isinstance(match, str) and 8 <= len(normalize(match)) <= WINDOW_LIMIT:
            quote = normalize(match)
            if quote in normalize(passage) and quote not in snippets:
                snippets.append(quote)
                if len(snippets) == 2:
                    return snippets
    for quote in choose_windows(question, source, 2):
        if len(quote) >= 8 and quote not in snippets:
            snippets.append(quote)
            if len(snippets) == 2:
                break
    return snippets


def study_prompt(task, payload, schema, *, profile):
    if profile != EVIDENCE_FIRST or schema not in (VisualAnswerOutput, VisualAnswerReviewOutput):
        return structured_prompt(task, payload, schema, profile=profile)
    instruction, concise = structured_prompt(task, payload, schema, profile="concise")
    data = json.loads(concise)
    question, original = data["question"], payload["sources"]
    visual_ids = {source["source_id"] for source in original if source["kind"] == "page_image"}
    primary = named_visual_source(question, original, visual_ids, allow_flat_caption=True)
    ordered = sorted(original, key=lambda source: source["source_id"] != primary) if primary else original
    data["sources"] = []
    for source in ordered:
        item = compact_evidence(source)
        body = item.pop("text", "")
        passages = item.pop("text_evidence", [])
        if excerpts := prioritized_excerpts(question, source):
            item["key_quotes"] = excerpts
        item["text"] = body
        if passages:
            item["text_evidence"] = passages
        data["sources"].append(item)
    note = "key_quotes 是同编号下按问题找到的原文。核对完整原文、页图和所问对象后再作答或复核。"
    if payload.get("history") and schema is VisualAnswerOutput:
        instruction = instruction.removesuffix("历史只用于理解问题。") + note + "历史只用于理解问题。"
    else:
        instruction += note
    return instruction, json.dumps(data, ensure_ascii=False, separators=(",", ":"))
