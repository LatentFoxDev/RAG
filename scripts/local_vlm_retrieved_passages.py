"""把工作台实际返回的文字片段绑定成可引用来源，保持原页与原文内容。"""

import hashlib
import re
import unicodedata

from research_agent.retrieval import rank_chunks
from research_agent.unified_retrieval import chunk_page_id


def printed_text(text):
    cleaned = unicodedata.normalize("NFKC", text).replace("\u00ad", "")
    cleaned = re.sub(r"(?<=[^\W\d_])-\s*\n\s*(?=[^\W\d_])", "", cleaned)
    return "".join(cleaned.split())


def original_passages(payload, store, project_id, limit=3):
    pages = payload["sources"]
    if any(s["kind"] != "page_image" for s in pages):
        raise ValueError("本对照只处理真实检索返回的 PDF 原页")
    pool, parent = [], {}
    for source in pages:
        page_id = f"{source['document_id']}:p{source['page_number']}"
        for excerpt in source.get("text_evidence", ()):
            uid = excerpt["chunk_id"]
            original = store.get(project_id, "chunk", uid)
            quote = excerpt["quote"]
            start = excerpt.get("text_window_start", 0)
            if (
                start < 0
                or original["document_id"] != source["document_id"]
                or chunk_page_id(original) != page_id
                or original["locator"] != excerpt["locator"]
                or original["text"][start : start + len(quote)] != quote
                or original.get("section_path", []) != excerpt.get("section_path", [])
            ):
                raise ValueError("已返回片段与工作台本项目内存储的原文不一致")
            if uid in parent:
                raise ValueError("不同候选页返回了同一原文片段编号")
            parent[uid] = source
            pool.append(
                {
                    "id": uid,
                    "document_id": source["document_id"],
                    "title": source["title"],
                    "text": quote,
                    "locator": original["locator"],
                    "text_window_start": start,
                    "section_path": original.get("section_path", []),
                }
            )
    ranked = rank_chunks(payload["question"], pool, limit=min(limit, len(pool))) if pool else []
    chosen = {e["id"] for e in ranked}
    images = [
        {**s, "text_evidence": [e for e in s.get("text_evidence", ()) if e["chunk_id"] not in chosen]}
        for s in pages
    ]
    passages = []
    for i, e in enumerate(ranked, 1):
        p = parent[e["id"]]
        passages.append(
            {
                "source_id": f"T{i}",
                "kind": "chunk",
                "document_id": e["document_id"],
                "title": e["title"],
                "locator": e["locator"],
                "chunk_id": e["id"],
                "text": e["text"],
                "pdf_sha256": p["pdf_sha256"],
                "page_number": p["page_number"],
                "source_scope": "原 PDF 检索命中段",
                "section_path": e["section_path"],
                "text_window_start": e["text_window_start"],
                "paragraph_sha256": hashlib.sha256(e["text"].encode()).hexdigest(),
            }
        )
    return {**payload, "sources": [*passages, *images]}


def paragraph_locations(author, sources):
    """只把同一来源中完整、连续匹配的原段计为已核对。"""
    if author["target"]["status"] == "insufficient":
        return []
    cited = {ref["source_id"] for claim in author["target"]["claims"] for ref in claim["references"]}
    found = []
    for ref in (s for s in author["payload"]["sources"] if s["kind"] == "chunk" and s["source_id"] in cited):
        if hashlib.sha256(ref["text"].encode()).hexdigest() != ref["paragraph_sha256"]:
            raise ValueError("标注原段的文件指纹不一致")
        needle = printed_text(ref["text"])
        if len(needle) < 20:
            raise ValueError("完整标注段太短，无法可靠定位")
        locations = []
        for source in sources:
            fields = [("text", source.get("text", ""))]
            fields.extend(
                (f"passage.{i}", stem["quote"]) for i, stem in enumerate(source.get("text_evidence", ()))
            )
            for field, printed in fields:
                if needle in printed_text(printed):
                    locations.append(
                        {"source_id": source["source_id"], "page": source["page_number"], "field": field}
                    )
        found.append({"author_sha256": ref["paragraph_sha256"], "locations": locations})
    return found


def full_retrieved_passages(payload, store, project_id, *, across_paper):
    """从同一工作台项目的 SQLite 记录取出完整文字块，前四张原图保持相同。"""
    given = original_passages(payload, store, project_id)
    promoted = [s for s in given["sources"] if s["kind"] == "chunk"]
    pages = payload["sources"]
    if len({(p["document_id"], p["pdf_sha256"]) for p in pages}) != 1:
        raise ValueError("同篇原文对照要求候选属于同一 PDF")
    document = pages[0]["document_id"]
    page_hash = pages[0]["pdf_sha256"]
    if across_paper:
        candidates = [
            c for c in store.list(project_id, "chunk") if c["document_id"] == document and chunk_page_id(c)
        ]
        articles = rank_chunks(payload["question"], candidates, limit=len(promoted)) if promoted else []
    else:
        articles = [store.get(project_id, "chunk", s["chunk_id"]) for s in promoted]
    chosen = set()
    sources = []
    for i, record in enumerate(articles, 1):
        page = chunk_page_id(record)
        if record["document_id"] != document or not page.startswith(document + ":p"):
            raise ValueError("所取完整文字段与原论文不符")
        body = record["text"]
        sources.append(
            {
                "source_id": f"T{i}",
                "kind": "chunk",
                "document_id": document,
                "title": pages[0]["title"],
                "chunk_id": record["id"],
                "page_number": int(page.split(":p")[-1]),
                "text": body,
                "locator": record["locator"],
                "pdf_sha256": page_hash,
                "source_scope": "原 PDF 完整文字块",
                "section_path": record.get("section_path", []),
                "paragraph_sha256": hashlib.sha256(body.encode()).hexdigest(),
            }
        )
        chosen.add(record["id"])
    sources.extend(
        {**s, "text_evidence": [e for e in s.get("text_evidence", []) if e["chunk_id"] not in chosen]}
        for s in pages
    )
    return {**payload, "sources": sources}
