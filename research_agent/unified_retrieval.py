"""Merge the existing text retriever and visual page retrievers into one ranking."""

from __future__ import annotations

import re

from .multimodal import PAGE_PREVIEW_CHARS, RRF_K

MAX_PAGE_TEXT_EVIDENCE = 3
_PAGE_LOCATOR = re.compile(r"^第\s*(\d+)\s*页\s*·")


def chunk_page_id(chunk):
    match = _PAGE_LOCATOR.match(chunk.get("locator", ""))
    return f"{chunk['document_id']}:p{int(match.group(1))}" if match else ""


def merge_page_text_evidence(existing, incoming):
    """Keep distinct excerpts in priority order, independently of page ranking."""
    excerpts, chunk_ids, quotes = [], set(), set()
    for excerpt in (*existing, *incoming):
        chunk_id = excerpt["chunk_id"]
        quote = " ".join(excerpt["quote"].split())
        if not quote or chunk_id in chunk_ids or quote in quotes:
            continue
        excerpts.append(excerpt)
        chunk_ids.add(chunk_id)
        quotes.add(quote)
        if len(excerpts) == MAX_PAGE_TEXT_EVIDENCE:
            break
    return excerpts


def fuse_results(text_chunks, pages, visual_pages, image_pages, *, limit):
    """Fuse rankings, giving a PDF page at most one vote per retrieval channel.

    Only a stored PDF page and a page-specific original locator permit mapping a
    text chunk to a visual page. Other chunks remain independent text results.
    Rank fusion is a baseline, not a calibrated relevance probability.
    """
    pages_by_id = {page["id"]: page for page in pages}
    results = {}
    rankings = {"text": [], "visual": [], "image": []}

    def ensure_page(page_id):
        page = pages_by_id[page_id]
        if page_id not in results:
            results[page_id] = {
                "id": page_id,
                "kind": "page",
                "document_id": page["document_id"],
                "page_number": page["page_number"],
                "title": page["title"],
                "locator": page["locator"],
                "text": page.get("text", "")[:PAGE_PREVIEW_CHARS],
                "quote": None,
                "chunk_id": None,
                "chunk_locator": None,
                "text_evidence": [],
                "ranks": {},
            }
        return results[page_id]

    for chunk in text_chunks:
        text_rerank = (
            {
                "text_rerank_score": chunk["neural_score"],
                "text_rerank_model": chunk.get("neural_model", "CrossEncoder"),
            }
            if "neural_score" in chunk
            else {}
        )
        page_id = chunk_page_id(chunk)
        match = {
            key: chunk[key] for key in ("section_path", "matched_sentence", "match_span") if key in chunk
        }
        if page_id in pages_by_id:
            result = ensure_page(page_id)
            result["text_evidence"] = merge_page_text_evidence(
                result["text_evidence"],
                [{"chunk_id": chunk["id"], "quote": chunk["text"], "locator": chunk["locator"], **match}],
            )
            if result["chunk_id"] is not None:
                continue
            result.update(
                quote=chunk["text"],
                chunk_id=chunk["id"],
                chunk_locator=chunk["locator"],
                **text_rerank,
                **match,
            )
            key = page_id
        else:
            key = f"chunk:{chunk['id']}"
            if key in results:
                continue
            results[key] = {
                "id": key,
                "kind": "chunk",
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "locator": chunk["locator"],
                "text": chunk["text"],
                "quote": chunk["text"],
                "chunk_id": chunk["id"],
                "chunk_locator": chunk["locator"],
                "ranks": {},
                **text_rerank,
                **match,
            }
        rankings["text"].append(key)

    for name, channel in (("visual", visual_pages), ("image", image_pages)):
        seen = set()
        for page in channel:
            page_id = page["id"]
            # Ignore stale, malformed, or cross-project results rather than making
            # an unverified page appear in the current project's result list.
            if page_id not in pages_by_id or page_id in seen:
                continue
            seen.add(page_id)
            ensure_page(page_id)
            rankings[name].append(page_id)

    for channel, ids in rankings.items():
        for rank, key in enumerate(ids, 1):
            results[key]["ranks"][channel] = rank
    for result in results.values():
        result["score"] = sum(1 / (RRF_K + rank) for rank in result["ranks"].values())
    ordered = sorted(results.values(), key=lambda result: (-result["score"], result["id"]))
    return ordered[:limit]
