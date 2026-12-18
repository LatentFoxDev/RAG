"""判断已明确指定的原图表是否出现在本题所给、且来自同一文档的页图中。"""

import re
from collections import defaultdict

from scripts.local_vlm_evidence_format import VISUAL_COMPARISON, VISUAL_REFERENCE
from scripts.local_vlm_vector_charts import text_lines
from scripts.prepare_local_vlm_caption_focus import MULTIPLE, canonical, caption_fragments

SCHEMA = "original-document-caption-membership-v1"
SCOPED_PROOF = "original-document-caption-membership-v2"
REQUIRES = re.compile(
    r"\b(?:according to|using|for|in|from|shown in|based on)\s+(?:the\s+)?(?:figure|fig\.?|table)\s*\d|(?:据|根据|参照|使用|从)?\s*[图表]\s*\d+\s*(?:中|里|所示|显示)",
    re.I,
)


def original_index(pdf, fingerprint):
    labels = defaultdict(list)
    pages = {}
    for i, page in enumerate(pdf, 1):
        raw = page.get_text()
        printed = dict(caption_fragments(text_lines(page)))
        for label in printed:
            labels[label].append(i)
        mentions = {canonical(m["label"], m["number"]) for m in VISUAL_REFERENCE.finditer(raw)}
        pages[str(i)] = {
            "readable": len(raw.strip()) >= 40,
            "mentions": sorted(mentions),
            "printed": sorted(printed),
        }
    return {"schema": SCHEMA, "pdf_sha256": fingerprint, "pages": pages, "labels": dict(labels)}


def requested_label(q):
    if not REQUIRES.search(q) or MULTIPLE.search(q) or VISUAL_COMPARISON.search(q):
        return None
    refs = list(VISUAL_REFERENCE.finditer(q))
    if any(re.match(r"^(?:[a-zA-Z]|\s*\([a-zA-Z]\))", q[m.end() :]) for m in refs):
        return None
    names = {canonical(m["label"], m["number"]) for m in refs}
    return next(iter(names)) if len(names) == 1 else None


def source_scope(sources):
    return [[s["source_id"], s["page_number"], s["image_sha256"]] for s in sources]


def page_membership(payload, index):
    sources = payload["sources"]
    label = requested_label(payload["question"])
    if not sources or not label or any(s["kind"] != "page_image" for s in sources):
        return None
    if len({s["source_id"] for s in sources}) != len(sources):
        return None
    fingerprints = {s["pdf_sha256"] for s in sources}
    if len(fingerprints) != 1:
        return None
    fingerprint = next(iter(fingerprints))
    record = index.get(fingerprint)
    if not record or record["pdf_sha256"] != fingerprint or record["schema"] != SCHEMA:
        return None
    locs = record["labels"].get(label, [])
    if len(locs) != 1:
        return None
    offered = [record["pages"].get(str(s["page_number"])) for s in sources]
    if any(r is None for r in offered):
        return None
    found = [s["source_id"] for s in sources if s["page_number"] == locs[0]]
    if len(found) > 1:
        return None
    if not found and any(not r["readable"] or label in r["mentions"] for r in offered):
        return None
    return {
        "schema": SCOPED_PROOF,
        "pdf_sha256": fingerprint,
        "label": label,
        "supplied_source_ids": found,
        "source_scope": source_scope(sources),
        "status": "printed_in_supplied_pages" if found else "printed_outside_supplied_pages",
    }


def view_membership(payload, proof):
    ids = proof["supplied_source_ids"]
    if proof["schema"] not in (SCHEMA, SCOPED_PROOF) or proof["label"] != requested_label(
        payload["question"]
    ):
        raise ValueError("图表所在页的核验记录无效")
    sources = payload["sources"]
    if not sources or any(
        s["kind"] != "page_image" or s["pdf_sha256"] != proof["pdf_sha256"] for s in sources
    ):
        raise ValueError("图表核验与所给原 PDF 不一致")
    if proof["schema"] == SCOPED_PROOF and proof.get("source_scope") != source_scope(sources):
        raise ValueError("图表核验对应的候选页、图像或来源顺序发生变化")
    if (
        len(ids) > 1
        or not set(ids).issubset({s["source_id"] for s in sources})
        or proof["status"] != ("printed_in_supplied_pages" if ids else "printed_outside_supplied_pages")
    ):
        raise ValueError("印刷图表所在页与证据清单不一致")
    return {
        "requested": proof["label"],
        "status": proof["status"],
        "supplied_evidence_ids": [s + ".I" for s in ids],
    }
