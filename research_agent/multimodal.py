"""Project-scoped, page-level visual retrieval with inspectable rank fusion."""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
from io import BytesIO
from time import perf_counter

import numpy as np
import pymupdf

from .retrieval import rank_chunks
from .retrieval_snapshots import SnapshotConflict
from .visual_encoder import VisualModelError, normalize_vectors

MAX_PAGES_PER_SEARCH = 5000
MAX_QUERY_IMAGE_BYTES = 4 * 1024 * 1024
RENDER_VERSION = f"pymupdf-{pymupdf.VersionBind}-max1536-v1"
RRF_K = 60
CANDIDATE_LIMIT = 100
PAGE_PREVIEW_CHARS = 1200


def _checked_asset(store, project_id, document_id):
    asset = store.pdf_asset(project_id, document_id, include_data=True)
    if asset is None:
        raise ValueError("这份资料没有保存 PDF 原件；请重新上传原文件。")
    if hashlib.sha256(asset["pdf"]).hexdigest() != asset["sha256"]:
        raise ValueError("PDF 原件校验失败，已停止处理。")
    return asset


def render_page(pdf: bytes, page_number: int) -> bytes:
    if type(page_number) is not int or page_number < 1:
        raise ValueError("页码无效。")
    try:
        with pymupdf.open(stream=pdf, filetype="pdf") as doc:
            if page_number > len(doc):
                raise ValueError("页码超出 PDF 范围。")
            page = doc[page_number - 1]
            width, height = float(page.rect.width), float(page.rect.height)
            if not all(math.isfinite(value) and value > 0 for value in (width, height)):
                raise ValueError("PDF 页面尺寸无效。")
            scale = min(2.0, 1536.0 / max(width, height))
            pixmap = page.get_pixmap(
                matrix=pymupdf.Matrix(scale, scale), alpha=False, colorspace=pymupdf.csRGB
            )
            if pixmap.width * pixmap.height > 2_400_000:
                raise ValueError("PDF 页面渲染尺寸超限。")
            return pixmap.tobytes("png")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("PDF 页面无法渲染。") from exc


def preview_page(store, project_id, document_id, page_number):
    asset = _checked_asset(store, project_id, document_id)
    return render_page(asset["pdf"], page_number)


def original_pdf(store, project_id, document_id):
    return _checked_asset(store, project_id, document_id)["pdf"]


def _decode_image(value: str | None) -> bytes | None:
    if value is None:
        return None
    if len(value) > ((MAX_QUERY_IMAGE_BYTES + 2) // 3) * 4:
        raise ValueError("检索图片不能超过 4 MB。")
    try:
        raw = base64.b64decode(value, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("检索图片编码无效。") from exc
    if not raw or len(raw) > MAX_QUERY_IMAGE_BYTES:
        raise ValueError("检索图片不能为空或超过 4 MB。")
    # Validate before expensive model loading and guard decompression bombs.
    from PIL import Image, UnidentifiedImageError

    try:
        with Image.open(BytesIO(raw)) as img:
            if img.format not in {"PNG", "JPEG", "WEBP"} or getattr(img, "n_frames", 1) != 1:
                raise ValueError("只支持单帧 PNG、JPEG 或 WebP 图片。")
            if img.width * img.height > 20_000_000:
                raise ValueError("检索图片像素过大，请缩小后重试。")
            img.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("检索图片损坏或尺寸过大。") from exc
    return raw


def _read_page_rows(store, project_id, document_ids=None, *, limit_pages=True, include_text=True):
    documents = store.document_metadata(project_id)
    if document_ids is not None:
        if not document_ids or len(set(document_ids)) != len(document_ids):
            raise ValueError("资料选择不能为空或包含重复项。")
        for document_id in document_ids:
            store.get(project_id, "document", document_id)
    selected = {doc["id"]: doc for doc in documents if document_ids is None or doc["id"] in document_ids}
    text_column = "p.text" if include_text else "NULL"
    with store.connect() as conn:
        raw = conn.execute(
            f"SELECT p.document_id,p.page_number,{text_column},a.sha256 FROM pdf_pages p "
            "JOIN pdf_assets a ON a.project_id=p.project_id AND a.document_id=p.document_id "
            "WHERE p.project_id=? ORDER BY p.document_id,p.page_number",
            (project_id,),
        ).fetchall()
    pages = [
        {
            "id": f"{doc_id}:p{page}",
            "document_id": doc_id,
            "page_number": page,
            "title": selected[doc_id]["title"],
            **({"text": text} if include_text else {}),
            "locator": f"第 {page} 页",
            "pdf_sha256": sha,
        }
        for doc_id, page, text, sha in raw
        if doc_id in selected
    ]
    if limit_pages and len(pages) > MAX_PAGES_PER_SEARCH:
        raise ValueError(f"本次选择超过 {MAX_PAGES_PER_SEARCH} 页，请缩小资料范围。")
    return pages


def read_page_texts(store, project_id, pages):
    if not pages:
        return {}
    scope = json.dumps([(page["document_id"], page["page_number"], page["pdf_sha256"]) for page in pages])
    with store.connect() as conn:
        rows = conn.execute(
            """SELECT p.document_id, p.page_number, p.text
               FROM json_each(?) AS wanted CROSS JOIN pdf_pages AS p
               JOIN pdf_assets AS a ON a.project_id=p.project_id AND a.document_id=p.document_id
               WHERE p.project_id=? AND p.document_id=json_extract(wanted.value, '$[0]')
                 AND p.page_number=json_extract(wanted.value, '$[1]')
                 AND a.sha256=json_extract(wanted.value, '$[2]')""",
            (scope, project_id),
        )
        texts = {f"{doc_id}:p{page_number}": text for doc_id, page_number, text in rows}
    if len(texts) != len(pages):
        raise SnapshotConflict("PDF 原页已发生变化，请重新检索。")
    return texts


def _attach_page_previews(store, project_id, pages):
    pending = [page for page in pages if "text" not in page]
    texts = read_page_texts(store, project_id, pending)
    for page in pages:
        page["text"] = page.get("text", texts.get(page["id"], ""))[:PAGE_PREVIEW_CHARS]


def index_document(store, project_id: str, document_id: str, encoder, *, batch_size: int = 1):
    if not 1 <= batch_size <= 4:
        raise ValueError("索引批量大小无效。")
    started = perf_counter()
    asset = _checked_asset(store, project_id, document_id)
    with store.connect() as conn:
        existing = conn.execute(
            "SELECT page_number, vector_json FROM visual_page_vectors WHERE project_id=? AND document_id=? "
            "AND model_id=? AND pdf_sha256=? AND render_version=?",
            (project_id, document_id, encoder.identity, asset["sha256"], RENDER_VERSION),
        ).fetchall()
    valid = set()
    for page_number, vector_json in existing:
        try:
            vector = normalize_vectors([json.loads(vector_json)], 1)
            if getattr(encoder, "dimension", vector.shape[1]) != vector.shape[1]:
                continue
            if 1 <= page_number <= asset["page_count"]:
                valid.add(page_number)
        except (TypeError, ValueError, json.JSONDecodeError, VisualModelError):
            pass
    pending = [page for page in range(1, asset["page_count"] + 1) if page not in valid]
    for start in range(0, len(pending), batch_size):
        numbers = pending[start : start + batch_size]
        images = [render_page(asset["pdf"], page) for page in numbers]
        vectors = normalize_vectors(encoder.encode_images(images), len(images))
        if getattr(encoder, "dimension", vectors.shape[1]) != vectors.shape[1]:
            raise VisualModelError("视觉模型返回的向量维度与配置不一致。")
        rows = [
            (
                project_id,
                document_id,
                page,
                encoder.identity,
                asset["sha256"],
                RENDER_VERSION,
                hashlib.sha256(image).hexdigest(),
                json.dumps(vector.tolist(), allow_nan=False),
            )
            for page, image, vector in zip(numbers, images, vectors, strict=True)
        ]
        with store.lock, store.connect() as conn:
            current = conn.execute(
                "SELECT sha256 FROM pdf_assets WHERE project_id=? AND document_id=?",
                (project_id, document_id),
            ).fetchone()
            if current is None or current[0] != asset["sha256"]:
                raise ValueError("索引期间 PDF 原件发生变化，请重试。")
            conn.executemany("INSERT OR REPLACE INTO visual_page_vectors VALUES (?,?,?,?,?,?,?,?)", rows)
    return {
        "document_id": document_id,
        "pages": asset["page_count"],
        "indexed_now": len(pending),
        "already_indexed": len(valid),
        "model": encoder.identity,
        "renderer": RENDER_VERSION,
        "elapsed_ms": round((perf_counter() - started) * 1000),
    }


def multimodal_status(store, project_id: str, encoder=None, late_encoder=None):
    pages = _read_page_rows(store, project_id, limit_pages=False, include_text=False)
    grouped = {}
    for page in pages:
        entry = grouped.setdefault(
            page["document_id"], {"document_id": page["document_id"], "title": page["title"], "pages": 0}
        )
        entry["pages"] += 1
    indexed = {}
    late_indexed = {}
    if encoder is not None:
        with store.connect() as conn:
            for doc_id, count in conn.execute(
                "SELECT v.document_id,COUNT(*) FROM visual_page_vectors v "
                "JOIN pdf_assets a ON a.project_id=v.project_id AND a.document_id=v.document_id "
                "WHERE v.project_id=? AND v.model_id=? AND v.pdf_sha256=a.sha256 AND v.render_version=? "
                "GROUP BY v.document_id",
                (project_id, encoder.identity, RENDER_VERSION),
            ):
                indexed[doc_id] = count
    if late_encoder is not None:
        with store.connect() as conn:
            for doc_id, count in conn.execute(
                "SELECT v.document_id,COUNT(*) FROM visual_page_multivectors v "
                "JOIN pdf_assets a ON a.project_id=v.project_id AND a.document_id=v.document_id "
                "WHERE v.project_id=? AND v.model_id=? AND v.pdf_sha256=a.sha256 AND v.render_version=? "
                "GROUP BY v.document_id",
                (project_id, late_encoder.identity, RENDER_VERSION),
            ):
                late_indexed[doc_id] = count
    return [
        {
            **entry,
            "indexed_pages": indexed.get(doc_id, 0),
            "late_indexed_pages": late_indexed.get(doc_id, 0) if late_encoder is not None else None,
        }
        for doc_id, entry in grouped.items()
    ]


def _visual_vectors(store, project_id, pages, encoder):
    wanted = {(page["document_id"], page["page_number"]): page for page in pages}
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT document_id,page_number,pdf_sha256,vector_json FROM visual_page_vectors "
            "WHERE project_id=? AND model_id=? AND render_version=?",
            (project_id, encoder.identity, RENDER_VERSION),
        ).fetchall()
    decoded = []
    for doc_id, page_no, sha, value in rows:
        page = wanted.get((doc_id, page_no))
        if page is None or page["pdf_sha256"] != sha:
            continue
        try:
            vector = normalize_vectors([json.loads(value)], 1)[0]
            if getattr(encoder, "dimension", len(vector)) != len(vector):
                raise VisualModelError("视觉索引维度与模型配置不一致。")
        except (TypeError, ValueError, json.JSONDecodeError, VisualModelError) as exc:
            raise VisualModelError("视觉索引数据损坏，请重新建立该资料的视觉索引。") from exc
        decoded.append((page, vector))
    return decoded


def search_pages(
    store,
    project_id,
    query,
    image_base64,
    mode,
    limit,
    encoder=None,
    document_ids=None,
    *,
    include_preview=True,
):
    started = perf_counter()
    query = query.strip()
    image = _decode_image(image_base64)
    if not query and image is None:
        raise ValueError("请填写文字问题或上传一张检索图片。")
    if mode not in {"lexical", "visual", "hybrid"}:
        raise ValueError("检索方式无效。")
    if mode == "lexical" and (not query or image is not None):
        raise ValueError("文字检索需要文字问题，且不能使用图片。")
    use_lexical = bool(query and mode in {"lexical", "hybrid"})
    pages = _read_page_rows(store, project_id, document_ids, include_text=use_lexical)
    if not pages:
        return {"results": [], "trace": {"page_count": 0, "indexed_pages": 0, "channels": [], "warnings": []}}
    rankings = {}
    scores = {}
    warnings = []
    if use_lexical:
        lexical = rank_chunks(query, [page for page in pages if page["text"].strip()], limit=CANDIDATE_LIMIT)
        rankings["lexical"] = [page["id"] for page in lexical]
        scores["lexical"] = {page["id"]: page["score"] for page in lexical}
    indexed = []
    if mode in {"visual", "hybrid"}:
        if encoder is None:
            raise VisualModelError("未配置视觉模型；请使用多模态启动方式，不能自动改用纯文字检索。")
        indexed = _visual_vectors(store, project_id, pages, encoder)
        if not indexed:
            raise VisualModelError("所选资料没有可用的视觉索引，请先建立索引。")
        if len(indexed) < len(pages):
            warnings.append(f"仅 {len(indexed)}/{len(pages)} 页已建立视觉索引，未索引页不会进入视觉召回。")
        matrix = np.stack([vector for _, vector in indexed])
        for channel, vector in (
            ("text_to_image", None if not query else encoder.encode_texts([query])),
            ("image_to_image", None if image is None else encoder.encode_images([image])),
        ):
            if vector is None:
                continue
            if channel == "text_to_image":
                query_vectors, truncated = vector
                if truncated[0]:
                    warnings.append("视觉模型的问题超过长度上限，尾部已截断；文字召回仍使用完整问题。")
                query_vector = normalize_vectors(query_vectors, 1)[0]
            else:
                query_vector = normalize_vectors(vector, 1)[0]
            if matrix.shape[1] != len(query_vector):
                raise VisualModelError("视觉索引和查询向量维度不一致，请重新建立索引。")
            similarities = matrix @ query_vector
            order = sorted(range(len(indexed)), key=lambda i: (-float(similarities[i]), indexed[i][0]["id"]))
            order = order[:CANDIDATE_LIMIT]
            rankings[channel] = [indexed[i][0]["id"] for i in order]
            scores[channel] = {indexed[i][0]["id"]: float(similarities[i]) for i in order}
        warnings.append("视觉相似度是排序分数，不等于证据正确性；请查看原页核对图表。")
    positions = {
        channel: {page_id: rank for rank, page_id in enumerate(ids, 1)} for channel, ids in rankings.items()
    }
    union = set().union(*(set(ids) for ids in rankings.values())) if rankings else set()
    by_id = {page["id"]: page for page in pages}
    output = []
    for page_id in union:
        per_channel = {channel: positions[channel].get(page_id) for channel in rankings}
        fused = sum(1 / (RRF_K + rank) for rank in per_channel.values() if rank is not None)
        page = by_id[page_id]
        output.append(
            {
                **page,
                "score": fused,
                "ranks": per_channel,
                "channel_scores": {channel: scores[channel].get(page_id) for channel in rankings},
            }
        )
    output.sort(key=lambda row: (-row["score"], row["id"]))
    results = output[:limit]
    if include_preview:
        _attach_page_previews(store, project_id, results)
    return {
        "results": results,
        "trace": {
            "page_count": len(pages),
            "indexed_pages": len(indexed),
            "channels": list(rankings),
            "candidate_limit_per_channel": CANDIDATE_LIMIT,
            "rrf_k": RRF_K,
            "model": encoder.identity if encoder is not None and indexed else None,
            "renderer": RENDER_VERSION,
            "elapsed_ms": round((perf_counter() - started) * 1000),
            "warnings": warnings,
        },
    }
