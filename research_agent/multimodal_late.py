"""Persist page multi-vectors and rank with query-token MaxSim."""

from __future__ import annotations

import hashlib
import zlib
from time import perf_counter

import numpy as np

from .colsmol_encoder import validate_multivector
from .multimodal import RENDER_VERSION, _attach_page_previews, _checked_asset, _read_page_rows, render_page
from .visual_encoder import VisualModelError


def _pack(vectors):
    values = validate_multivector(vectors)
    if np.max(np.abs(values)) > np.finfo(np.float16).max:
        raise VisualModelError("文档多向量数值超出存储范围。")
    values = values.astype("<f2")
    return values.shape[0], values.shape[1], zlib.compress(values.tobytes(order="C"), level=1)


def _unpack(tokens, dimension, packed):
    if type(tokens) is not int or type(dimension) is not int or not 1 <= tokens <= 4096 or dimension != 128:
        raise VisualModelError("文档多向量索引的维度无效。")
    expected = tokens * dimension * 2
    try:
        decoder = zlib.decompressobj()
        data = decoder.decompress(packed, expected + 1)
        if len(data) != expected or not decoder.eof or decoder.unused_data:
            raise ValueError
        return validate_multivector(np.frombuffer(data, dtype="<f2").reshape(tokens, dimension))
    except (ValueError, TypeError, zlib.error) as exc:
        raise VisualModelError("文档多向量索引损坏，请重新建立。") from exc


def index_late_document(store, project_id, document_id, encoder):
    started = perf_counter()
    asset = _checked_asset(store, project_id, document_id)
    with store.connect() as conn:
        existing = conn.execute(
            "SELECT page_number,token_count,dimension,compressed_vectors FROM visual_page_multivectors "
            "WHERE project_id=? AND document_id=? AND model_id=? AND pdf_sha256=? AND render_version=?",
            (project_id, document_id, encoder.identity, asset["sha256"], RENDER_VERSION),
        ).fetchall()
    valid = set()
    for page, tokens, dimension, packed in existing:
        try:
            _unpack(tokens, dimension, packed)
            if 1 <= page <= asset["page_count"]:
                valid.add(page)
        except VisualModelError:
            pass
    pending = [page for page in range(1, asset["page_count"] + 1) if page not in valid]
    for page in pending:
        image = render_page(asset["pdf"], page)
        vectors = encoder.encode_images([image])
        if len(vectors) != 1:
            raise VisualModelError("文档视觉模型返回的页面数不匹配。")
        tokens, dimension, packed = _pack(vectors[0])
        with store.lock, store.connect() as conn:
            current = conn.execute(
                "SELECT sha256 FROM pdf_assets WHERE project_id=? AND document_id=?",
                (project_id, document_id),
            ).fetchone()
            if current is None or current[0] != asset["sha256"]:
                raise ValueError("索引期间 PDF 原件发生变化，请重试。")
            conn.execute(
                "INSERT OR REPLACE INTO visual_page_multivectors VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    project_id,
                    document_id,
                    page,
                    encoder.identity,
                    asset["sha256"],
                    RENDER_VERSION,
                    hashlib.sha256(image).hexdigest(),
                    tokens,
                    dimension,
                    packed,
                ),
            )
    return {
        "document_id": document_id,
        "pages": asset["page_count"],
        "indexed_now": len(pending),
        "already_indexed": len(valid),
        "model": encoder.identity,
        "renderer": RENDER_VERSION,
        "elapsed_ms": round((perf_counter() - started) * 1000),
    }


def search_late_pages(
    store,
    project_id,
    query,
    limit,
    encoder,
    document_ids=None,
    *,
    query_vector=None,
    include_preview=True,
):
    started = perf_counter()
    if not query.strip():
        raise ValueError("文档多向量检索需要输入文字问题。")
    pages = _read_page_rows(store, project_id, document_ids, include_text=False)
    if not pages:
        return {"results": [], "trace": {"page_count": 0, "indexed_pages": 0, "channels": [], "warnings": []}}
    wanted = {(page["document_id"], page["page_number"]): page for page in pages}
    if query_vector is None:
        query_vector = encoder.encode_query(query)
    query_vector = validate_multivector(query_vector, maximum=1024)
    indexed, scores, batch_pages, batch_vectors = [], [], [], []

    def score_batch():
        if not batch_vectors:
            return
        values = encoder.maxsim(query_vector, batch_vectors)
        if len(values) != len(batch_pages) or not all(np.isfinite(value) for value in values):
            raise VisualModelError("文档多向量排序结果无效。")
        indexed.extend(batch_pages)
        scores.extend(values)
        batch_pages.clear()
        batch_vectors.clear()

    # Stream compressed SQLite rows and score up to eight pages at a time. A
    # large project no longer needs all of its page vectors resident in RAM.
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT document_id,page_number,pdf_sha256,token_count,dimension,compressed_vectors "
            "FROM visual_page_multivectors WHERE project_id=? AND model_id=? AND render_version=?",
            (project_id, encoder.identity, RENDER_VERSION),
        )
        for document_id, page_number, sha, tokens, dimension, packed in rows:
            page = wanted.get((document_id, page_number))
            if page is None or page["pdf_sha256"] != sha:
                continue
            batch_pages.append(page)
            batch_vectors.append(_unpack(tokens, dimension, packed))
            if len(batch_vectors) == 8:
                score_batch()
        score_batch()
    if not indexed:
        raise VisualModelError("所选资料没有文档多向量索引，请先建立索引。")
    order = sorted(range(len(indexed)), key=lambda index: (-scores[index], indexed[index]["id"]))
    result = []
    for rank, index in enumerate(order[:limit], 1):
        page = indexed[index]
        result.append(
            {
                **page,
                "score": float(scores[index]),
                "ranks": {"colsmol": rank},
                "channel_scores": {"colsmol": float(scores[index])},
            }
        )
    if include_preview:
        _attach_page_previews(store, project_id, result)
    warnings = ["页面相关性分数不能证明图表结论，请打开原页核对。"]
    if len(indexed) < len(pages):
        warnings.append(f"仅 {len(indexed)}/{len(pages)} 页已建立文档多向量索引，未索引页面不会参与召回。")
    return {
        "results": result,
        "trace": {
            "page_count": len(pages),
            "indexed_pages": len(indexed),
            "channels": ["colsmol"],
            "model": encoder.identity,
            "renderer": RENDER_VERSION,
            "elapsed_ms": round((perf_counter() - started) * 1000),
            "warnings": warnings,
        },
    }
