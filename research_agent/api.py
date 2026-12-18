import asyncio
import base64
import hashlib
import hmac
import json
import threading
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Literal
from urllib.parse import urlparse

import httpx
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import SecretStr
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import PROJECT_NAME, __version__
from .claim_evidence_audit import list_claim_evidence_audits, review_claim_evidence, review_context
from .comparison import compare_documents
from .config import Settings
from .db import NotFoundError, Store, now, uid
from .demo import seed_demo
from .documents import add_document
from .evidence import bind_evidence, grounded_text, source_scope
from .exports import export_report
from .llm import ModelClient, ModelError
from .retrieval_snapshots import SnapshotBusy, SnapshotConflict
from .schemas import (
    AnswerFromRetrievalInput,
    AnswerOutput,
    AnswerReviewOutput,
    ChatInput,
    ClaimReview,
    ComparisonInput,
    DocumentCreate,
    ExperimentCreate,
    MemoryCreate,
    MemoryPatch,
    ModelConnectionOutput,
    MultimodalSearchInput,
    ProjectCreate,
    ProjectPatch,
    QueryInput,
    ReportPatch,
    RetrievalDiagnosticInput,
    UnifiedSearchInput,
    URLInput,
)
from .semantic import EmbeddingError
from .sources import SourceError
from .text_retrieval import TextRetrieval
from .visual_encoder import VisualModelError

MAX_BACKUP_PDF_BYTES = 100 * 1024 * 1024


def create_app(settings: Settings | None = None, model: ModelClient | None = None):
    settings = settings or Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    store = Store(settings.data_dir / "research.sqlite")
    model = model or ModelClient(settings)
    local_answer = None
    if settings.local_answer_base_url:
        local_answer = ModelClient(
            settings.model_copy(
                update={
                    "model_base_url": settings.local_answer_base_url,
                    "model_name": settings.local_answer_model_name.strip(),
                    "model_api_key": SecretStr(""),
                    "model_allow_no_key": True,
                    "model_deepseek_thinking": "default",
                    "model_max_tokens": min(settings.model_max_tokens, 1024),
                }
            ),
            transport=getattr(model, "transport", None),
            local_answer=True,
        )
    text_retrieval = TextRetrieval(store, settings)
    app = FastAPI(title=f"{PROJECT_NAME} 科研工作台", version=__version__)
    app.state.store = store
    app.state.text_retrieval = text_retrieval
    app.state.settings = settings
    app.state.visual_encoder = None
    app.state.colsmol_encoder = None
    app.state.multimodal_reranker = None
    visual_lock = threading.Lock()
    visual_execution_lock = threading.RLock()
    unified_lock = asyncio.Lock()
    gpu_lock = asyncio.Lock()
    share_gpu = settings.local_answer_share_gpu and local_answer is not None

    def get_visual_encoder():
        if app.state.visual_encoder is not None:
            return app.state.visual_encoder
        if not settings.visual_model_dir:
            raise VisualModelError("未配置视觉模型，请使用多模态启动方式。")
        with visual_lock:
            if app.state.visual_encoder is None:
                from .visual_encoder import VisualEncoder

                device = (
                    settings.visual_device
                    if settings.image_visual_device == "inherit"
                    else settings.image_visual_device
                )
                app.state.visual_encoder = VisualEncoder(settings.visual_model_dir, device)
        return app.state.visual_encoder

    def get_colsmol_encoder():
        if app.state.colsmol_encoder is not None:
            if share_gpu and getattr(app.state.colsmol_encoder, "device", "") == "cuda":
                try:
                    app.state.colsmol_encoder.model.to("cuda")
                except RuntimeError as exc:
                    raise VisualModelError("文档视觉模型无法移入显存，请检查 GPU 占用。") from exc
            return app.state.colsmol_encoder
        if not settings.colsmol_adapter_dir or not settings.colsmol_base_dir:
            raise VisualModelError("未配置文档视觉模型，请使用多模态启动方式。")
        with visual_lock:
            if app.state.colsmol_encoder is None:
                from .colsmol_encoder import ColSmolEncoder

                app.state.colsmol_encoder = ColSmolEncoder(
                    settings.colsmol_adapter_dir, settings.colsmol_base_dir, settings.visual_device
                )
        return app.state.colsmol_encoder

    def get_multimodal_reranker():
        if app.state.multimodal_reranker is not None:
            return app.state.multimodal_reranker
        with visual_lock:
            if app.state.multimodal_reranker is None:
                from .multimodal_reranker import QwenVLReranker, RemoteQwenVLReranker

                if settings.multimodal_reranker_url:
                    app.state.multimodal_reranker = RemoteQwenVLReranker(
                        settings.multimodal_reranker_url,
                        settings.multimodal_reranker_token.get_secret_value(),
                    )
                else:
                    app.state.multimodal_reranker = QwenVLReranker(
                        settings.multimodal_reranker_path,
                        settings.multimodal_reranker_device,
                        settings.multimodal_reranker_batch_size,
                        quantization=settings.multimodal_reranker_quantization,
                    )
        return app.state.multimodal_reranker

    def guarded_visual(function):
        # Both models may use the same 4 GB GPU; never run their inference concurrently.
        with visual_execution_lock:
            try:
                return function()
            finally:
                if share_gpu:
                    release_visual_gpu()

    async def run_visual(function):
        if not share_gpu:
            return await asyncio.to_thread(guarded_visual, function)
        async with gpu_lock:
            # /props 不唤醒睡眠中的 llama.cpp。上一次回答结束后等它交还显存。
            try:
                async with (
                    asyncio.timeout(10),
                    httpx.AsyncClient(trust_env=False, transport=getattr(model, "transport", None)) as client,
                ):
                    url = settings.local_answer_base_url.removesuffix("/v1") + "/props"
                    while True:
                        response = await client.get(url)
                        if response.status_code != 503:
                            props = response.raise_for_status().json()
                            if isinstance(props, dict) and props.get("is_sleeping") is True:
                                break
                        await asyncio.sleep(0.15)
            except (TimeoutError, ValueError, httpx.HTTPError) as exc:
                raise VisualModelError("未能确认本地回答模型已释放显存，请稍后重试。") from exc
            return await asyncio.to_thread(guarded_visual, function)

    def release_visual_gpu():
        import gc

        # ColSmol 可在内存中保留权重，量化重排器则重新加载以免破坏 NF4 状态。
        encoder = app.state.colsmol_encoder
        if getattr(encoder, "device", "") == "cuda":
            try:
                encoder.model.to("cpu")
            except RuntimeError:
                # 内存不足时丢弃缓存，下一次检索重新加载。
                app.state.colsmol_encoder = None
                del encoder
        for name in ("visual_encoder", "multimodal_reranker"):
            if str(getattr(getattr(app.state, name), "device", "")).startswith("cuda"):
                setattr(app.state, name, None)
        # PyTorch 的分配器不会主动把空闲缓存交给另一个进程。
        import torch

        gc.collect()
        torch.cuda.empty_cache()

    @asynccontextmanager
    async def answer_device(client):
        if not share_gpu or client is not local_answer:
            yield
            return
        async with gpu_lock:
            # asyncio 请求取消后，已启动的检索线程仍可能在释放权重。
            await asyncio.to_thread(wait_visual_worker)
            yield

    def wait_visual_worker():
        with visual_execution_lock:
            pass

    def deepseek_vision_enabled():
        endpoint = urlparse(settings.model_base_url)
        return bool(
            settings.model_configured
            and endpoint.scheme == "https"
            and endpoint.hostname == "api.deepseek.com"
            and settings.visual_answer_model_name == "deepseek-flash"
        )

    if not settings.api_token.get_secret_value():
        app.add_middleware(
            TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
        )
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Content-Disposition"],
    )

    @app.middleware("http")
    async def access_control(request: Request, call_next):
        if request.url.path.startswith("/api") and request.method != "OPTIONS":
            origin = request.headers.get("origin")
            if origin:
                try:
                    parsed = urlparse(origin)
                except ValueError:
                    return JSONResponse({"detail": "无效的请求来源"}, status_code=403)
                if parsed.netloc != request.url.netloc and parsed.hostname not in ("localhost", "127.0.0.1"):
                    return JSONResponse({"detail": "不允许此来源访问本地科研服务"}, status_code=403)
            token = settings.api_token.get_secret_value()
            if token and request.url.path not in ("/api/health", "/api/settings"):
                supplied = request.headers.get("authorization", "")
                if not hmac.compare_digest(supplied.encode("utf-8"), f"Bearer {token}".encode("utf-8")):
                    return JSONResponse({"detail": "需要工作台访问令牌"}, status_code=401)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.url.path.startswith("/api"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(NotFoundError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=422)

    @app.exception_handler(SnapshotConflict)
    async def stale_snapshot(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(SnapshotBusy)
    async def busy_snapshot(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=423)

    @app.exception_handler(ModelError)
    async def model_failure(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(EmbeddingError)
    @app.exception_handler(VisualModelError)
    async def embedding_failure(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=503)

    @app.exception_handler(SourceError)
    async def source_failure(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/api/health")
    async def health():
        return dict(status="ok", version=__version__)

    @app.get("/api/settings")
    async def config():
        from .local_embeddings import MODEL_ID
        from .long_text_embeddings import LONG_MODEL_ID

        ranker_loaded = False
        ranker_error = None
        if settings.ranker_path:
            from .retrieval import load_ranker

            try:
                load_ranker(settings.ranker_path)
                ranker_loaded = True
            except (ValueError, OSError):
                ranker_error = "排序模型未能加载，请检查路径与模型格式。"
        url = urlparse(settings.model_base_url)
        return dict(
            model_configured=settings.model_configured,
            answer_model_configured=local_answer is not None or settings.model_configured,
            local_answer_model_name=local_answer.settings.model_name if local_answer is not None else "",
            visual_answer_configured=local_answer is not None or deepseek_vision_enabled(),
            model_name=settings.model_name,
            model_base_url=f"{url.scheme}://{url.hostname or ''}"
            + (f":{url.port}" if url.port else "")
            + url.path,
            search_provider="arXiv / Crossref / Europe PMC",
            search_configured=True,
            embedding_model=settings.embedding_model if text_retrieval.embedding else "",
            embedding_note=(
                "本地 MiniLM 使用前 128 个 token（含特殊 token）；较长文本的后续部分不会进入向量。"
                if text_retrieval.embedding is not None and settings.embedding_model == MODEL_ID
                else "长文本模式将片段分窗口后加权平均；其检索效果仍需单独评测。"
                if text_retrieval.embedding is not None and settings.embedding_model == LONG_MODEL_ID
                else ""
            ),
            ranker_loaded=ranker_loaded,
            ranker_error=ranker_error,
            multimodal_reranker_configured=bool(
                settings.multimodal_reranker_url or settings.multimodal_reranker_path
            ),
            multimodal_reranker_remote=bool(settings.multimodal_reranker_url),
            api_token_required=bool(settings.api_token.get_secret_value()),
            capabilities=dict(
                pdf=True,
                docx=True,
                web_import=True,
                training=True,
                persistent_memory=True,
                semantic_search=text_retrieval.embedding is not None,
            ),
        )

    @app.post("/api/settings/model-check")
    async def check_model_connection(target: Literal["main", "local"] = "main"):
        # Deliberately opt-in: this sends a fixed synthetic prompt and can incur charges.
        # Do not include stored documents, model output, upstream errors, or credentials.
        client = local_answer if target == "local" else model
        if client is None:
            raise HTTPException(503, "尚未配置本地回答模型。")
        started = perf_counter()
        calls = 0
        tokens = 0

        def count_call():
            nonlocal calls
            calls += 1

        def count_usage(value):
            nonlocal tokens
            tokens += value

        async with answer_device(client):
            await client.structured(
                task='连接检测：只返回 {"status":"ok"}。',
                payload={},
                schema=ModelConnectionOutput,
                before_call=count_call,
                on_usage=count_usage,
            )
        return {
            "status": "ok",
            "model_calls": calls,
            "reported_tokens": tokens,
            "elapsed_ms": round((perf_counter() - started) * 1000),
        }

    @app.get("/api/projects")
    async def projects():
        return store.projects()

    @app.post("/api/projects", status_code=201)
    async def create_project(data: ProjectCreate):
        return store.create_project(**data.model_dump())

    @app.patch("/api/projects/{pid}")
    async def edit_project(pid: str, data: ProjectPatch):
        before = store.project(pid)
        result = store.update_project(pid, data.model_dump(exclude_none=True))
        store.audit(pid, "project_updated", pid, before, result)
        return result

    @app.delete("/api/projects/{pid}")
    def delete_project(pid: str):
        store.delete_project(pid)
        return {"deleted": True}

    @app.get("/api/projects/{pid}/workspace")
    async def workspace(pid: str):
        return dict(
            project=store.project(pid),
            **{
                plural: store.list(pid, singular)
                for plural, singular in (
                    ("documents", "document"),
                    ("claims", "claim"),
                    ("memories", "memory"),
                    ("comparisons", "comparison"),
                    ("reports", "report"),
                    ("experiments", "experiment"),
                    ("messages", "message"),
                    ("conversations", "conversation"),
                )
            },
        )

    @app.post("/api/projects/{pid}/conversations", status_code=201)
    async def create_conversation(pid: str):
        return store.put(pid, "conversation", dict(title="", updated_at=now(), pending_snapshot_id=None))

    @app.delete("/api/projects/{pid}/conversations/{cid}")
    def delete_conversation(pid: str, cid: str):
        store.delete_conversation(pid, cid)
        return {"deleted": True}

    @app.get("/api/projects/{pid}/conversations/{cid}/retrieval")
    async def conversation_retrieval(pid: str, cid: str):
        from .retrieval_snapshots import pending_retrieval

        return await asyncio.to_thread(pending_retrieval, store, pid, cid)

    @app.post("/api/demo")
    async def demo():
        return {"project_id": seed_demo(store)}

    def answer_backend(*, visual=False):
        if local_answer is not None:
            return local_answer, local_answer.settings.model_name
        if visual and settings.model_name != settings.visual_answer_model_name:
            vision_settings = settings.model_copy(update={"model_name": settings.visual_answer_model_name})
            return ModelClient(
                vision_settings, transport=getattr(model, "transport", None)
            ), settings.visual_answer_model_name
        return model, settings.model_name

    def queue_document_text_index(pid: str, document: dict, background: BackgroundTasks):
        if text_retrieval.embedding is not None:
            background.add_task(text_retrieval.index_document_text, pid, document["id"])
        return document

    @app.post("/api/projects/{pid}/documents", status_code=201)
    async def create_document(pid: str, data: DocumentCreate, background: BackgroundTasks):
        document = add_document(store, pid, data.model_dump())
        return queue_document_text_index(pid, document, background)

    @app.post("/api/projects/{pid}/documents/upload", status_code=201)
    async def upload(pid: str, background: BackgroundTasks, file: UploadFile = File(...)):
        from .documents import parse_document

        store.project(pid)
        raw = await file.read(10 * 1024 * 1024 + 1)
        await file.close()
        if len(raw) > 10 * 1024 * 1024:
            raise HTTPException(413, "文件超过 10MB 限制")
        parsed = await asyncio.to_thread(parse_document, file.filename or "document.txt", raw)
        document = add_document(
            store,
            pid,
            dict(
                title=parsed.title,
                content=parsed.content,
                kind=parsed.kind,
                metadata=parsed.metadata,
                authors=parsed.metadata.get("authors", []),
                year=parsed.metadata.get("year"),
            ),
            pdf_data=parsed.pdf_data,
            pdf_pages=parsed.pdf_pages,
        )
        return queue_document_text_index(pid, document, background)

    @app.post("/api/projects/{pid}/documents/import", status_code=201)
    async def import_url(pid: str, data: URLInput, background: BackgroundTasks):
        from .sources import fetch_document

        store.project(pid)
        parsed = await fetch_document(data.url)
        document = add_document(
            store,
            pid,
            dict(
                title=parsed.title,
                content=parsed.content,
                url=parsed.metadata.get("url", data.url),
                kind=parsed.kind,
                metadata=parsed.metadata,
                authors=parsed.metadata.get("authors", []),
                year=parsed.metadata.get("year"),
            ),
            pdf_data=parsed.pdf_data,
            pdf_pages=parsed.pdf_pages,
        )
        return queue_document_text_index(pid, document, background)

    @app.post("/api/projects/{pid}/search")
    async def search(pid: str, data: QueryInput):
        from .sources import search_papers

        store.project(pid)
        result = await search_papers(data.query, data.limit, settings.search_api_key.get_secret_value())
        return dict(results=result, provider=result[0].get("provider", "arXiv") if result else "arXiv")

    @app.post("/api/projects/{pid}/retrieve")
    async def retrieve(pid: str, data: QueryInput):
        return dict(results=await text_retrieval.retrieve(pid, data.query, data.limit))

    @app.post("/api/projects/{pid}/retrieve/unified")
    async def unified_retrieve(pid: str, data: UnifiedSearchInput):
        from .multimodal import (
            CANDIDATE_LIMIT,
            PAGE_PREVIEW_CHARS,
            _decode_image,
            _read_page_rows,
            index_document,
            read_page_texts,
            search_pages,
        )
        from .multimodal_late import index_late_document, search_late_pages
        from .multimodal_reranker import MultimodalRerankerError, rerank_candidates
        from .retrieval_snapshots import corpus_revision, create_snapshot
        from .unified_retrieval import fuse_results

        store.project(pid)
        if data.conversation_id:
            store.get(pid, "conversation", data.conversation_id)
        revision = corpus_revision(store, pid)
        query = data.query.strip()
        query_image = _decode_image(data.image_base64)  # Validate before loading models or executing search.
        if not query and data.image_base64 is None:
            raise ValueError("请填写文字问题或上传一张检索图片。")
        started = perf_counter()
        warnings = []
        pages = await asyncio.to_thread(_read_page_rows, store, pid, include_text=False)
        by_page_id = {page["id"]: page for page in pages}
        document_ids = list(dict.fromkeys(page["document_id"] for page in pages))
        has_chunks = await asyncio.to_thread(store.has_chunks, pid)
        if query and text_retrieval.embedding is None and has_chunks:
            warnings.append("文字语义模型未启用，本次文字检索仅使用词面匹配。请使用多模态启动方式。")
        indexed_now = {"visual": 0, "image": 0}
        visual_used = False
        image_used = False
        reranker_configured = bool(
            settings.multimodal_reranker_url
            or settings.multimodal_reranker_path
            or app.state.multimodal_reranker
        )
        candidate_limit = (
            max(data.limit, settings.multimodal_reranker_candidates) if reranker_configured else data.limit
        )

        async with unified_lock:
            text_chunks = await text_retrieval.retrieve(pid, query, CANDIDATE_LIMIT) if query else []
            visual_results, image_results = [], []

            def visual_search():
                encoder = get_colsmol_encoder()
                # Reject unsupported queries before the potentially lengthy indexing step.
                query_vector = encoder.encode_query(query)
                for document_id in document_ids:
                    indexed_now["visual"] += index_late_document(store, pid, document_id, encoder)[
                        "indexed_now"
                    ]
                return search_late_pages(
                    store,
                    pid,
                    query,
                    CANDIDATE_LIMIT,
                    encoder,
                    query_vector=query_vector,
                    include_preview=False,
                )

            if query and pages:
                if app.state.colsmol_encoder is None and not (
                    settings.colsmol_adapter_dir and settings.colsmol_base_dir
                ):
                    warnings.append("文档视觉模型未启用，本次无法检索 PDF 图表和页面视觉信息。")
                else:
                    visual = await run_visual(visual_search)
                    visual_results = visual["results"]
                    visual_used = bool(visual_results)
                    warnings.extend(visual["trace"]["warnings"])

            def image_search():
                encoder = get_visual_encoder()
                for document_id in document_ids:
                    indexed_now["image"] += index_document(store, pid, document_id, encoder)["indexed_now"]
                return search_pages(
                    store,
                    pid,
                    "",
                    data.image_base64,
                    "visual",
                    CANDIDATE_LIMIT,
                    encoder,
                    include_preview=False,
                )

            if query_image is not None:
                if not pages:
                    warnings.append("当前课题没有保存 PDF 原件，以图检索没有可搜索的页面。")
                else:
                    images = await run_visual(image_search)
                    image_results = images["results"]
                    image_used = bool(image_results)
                    warnings.extend(images["trace"]["warnings"])
                    if settings.image_visual_device == "cpu":
                        warnings.append("图片相似度模型当前使用 CPU，以减少显存占用。")
            results = fuse_results(text_chunks, pages, visual_results, image_results, limit=candidate_limit)
            missing = [
                result
                for result in results
                if result["kind"] == "page" and "text" not in by_page_id[result["id"]]
            ]
            missing_pages = [by_page_id[result["id"]] for result in missing]
            if missing_pages:
                texts = await asyncio.to_thread(read_page_texts, store, pid, missing_pages)
                for result in missing:
                    text = texts[result["id"]]
                    by_page_id[result["id"]]["text"] = text
                    result["text"] = text[:PAGE_PREVIEW_CHARS]

        rerank_trace = {"status": "not_run", "reason": "not_configured", "candidates": 0}
        if reranker_configured and results:
            try:

                def run_reranker():
                    return rerank_candidates(
                        store,
                        pid,
                        query,
                        query_image,
                        results,
                        pages,
                        get_multimodal_reranker(),
                        limit=data.limit,
                    )

                async with unified_lock:
                    results, rerank_trace = await run_visual(run_reranker)
            except (MultimodalRerankerError, ValueError, OSError) as exc:
                warnings.append(f"多模态重排未完成：{exc} 已保留原检索排序。")
                rerank_trace = {"status": "failed", "reason": "rerank_failed", "candidates": len(results)}
                results = results[: data.limit]
            except Exception:
                warnings.append("多模态重排未完成，请检查模型和设备；已保留原检索排序。")
                rerank_trace = {"status": "failed", "reason": "rerank_failed", "candidates": len(results)}
                results = results[: data.limit]
        elif reranker_configured:
            rerank_trace = {"status": "not_run", "reason": "no_candidates", "candidates": 0}
        retrieval = {
            "results": results,
            "trace": {
                "text_semantic_configured": text_retrieval.embedding is not None,
                "visual_used": visual_used,
                "image_used": image_used,
                "pages": len(pages),
                "indexed_now": indexed_now,
                "elapsed_ms": round((perf_counter() - started) * 1000),
                "warnings": list(dict.fromkeys(warnings)),
                "multimodal_rerank": rerank_trace,
                "multimodal_rerank_remote": bool(settings.multimodal_reranker_url),
            },
        }
        snapshot = create_snapshot(
            store, pid, query, results, retrieval["trace"], revision, conversation_id=data.conversation_id
        )
        if data.conversation_id:
            retrieval["conversation"] = store.get(pid, "conversation", data.conversation_id)
        retrieval["snapshot_id"] = snapshot["id"]
        return retrieval

    @app.post("/api/projects/{pid}/answer-from-retrieval")
    async def answer_from_retrieval(pid: str, data: AnswerFromRetrievalInput):
        from .retrieval_snapshots import (
            ANSWER_TIMEOUT_SECONDS,
            assert_revision,
            claim_answer,
            commit_answer,
            release_answer,
        )
        from .visual_answer import answer_from_sources, prepare_sources

        snapshot, lease = claim_answer(store, pid, data.snapshot_id)
        if lease is None:
            return snapshot["answer_result"]
        try:
            async with asyncio.timeout(ANSWER_TIMEOUT_SECONDS):
                if local_answer is None and not settings.model_configured:
                    raise ModelError("尚未配置回答模型。检索结果已保留，配置模型后可重试。")
                sources, images = await asyncio.to_thread(
                    prepare_sources,
                    store,
                    pid,
                    snapshot["results"],
                    include_images=local_answer is not None or deepseek_vision_enabled(),
                )
                assert_revision(store, pid, snapshot)
                if not sources:
                    raise ValueError("本批结果没有可用于回答的原文或页面，请重新检索。")
                answer_model, answer_model_name = answer_backend(visual=bool(images))
                # Only the snapshot supplies evidence. History can clarify a follow-up question.
                documents = store.list(pid, "document")
                async with answer_device(answer_model):
                    result = await answer_from_sources(
                        answer_model,
                        snapshot["question"],
                        sources,
                        images,
                        documents,
                        history=store.conversation_history(pid, snapshot["conversation_id"])
                        if snapshot.get("conversation_id")
                        else [],
                    )
                result.update(snapshot_id=snapshot["id"], used_sources=sources)
                result["answer_trace"].update(
                    model=answer_model_name,
                    snapshot_id=snapshot["id"],
                    retrieval_reused=True,
                    retrieval=snapshot["trace"],
                )
                commit_answer(store, pid, snapshot["id"], lease, result)
                return result
        except TimeoutError:
            raise ModelError("本次回答超时，检索结果已保留，请稍后重试。") from None
        finally:
            release_answer(store, pid, snapshot["id"], lease)

    @app.get("/api/projects/{pid}/multimodal/status")
    async def multimodal_status(pid: str):
        from .multimodal import multimodal_status

        store.project(pid)
        encoder = app.state.visual_encoder
        if encoder is None and settings.visual_model_dir:
            encoder = await run_visual(get_visual_encoder)
        return {
            "configured": encoder is not None,
            "model": encoder.identity if encoder is not None else None,
            "colsmol_configured": bool(
                app.state.colsmol_encoder is not None
                or (settings.colsmol_adapter_dir and settings.colsmol_base_dir)
            ),
            "colsmol_loaded": app.state.colsmol_encoder is not None,
            "documents": await asyncio.to_thread(
                multimodal_status, store, pid, encoder, app.state.colsmol_encoder
            ),
        }

    @app.post("/api/projects/{pid}/multimodal/index/{document_id}")
    async def multimodal_index(pid: str, document_id: str):
        from .multimodal import index_document

        store.get(pid, "document", document_id)

        def run():
            return index_document(store, pid, document_id, get_visual_encoder())

        return await run_visual(run)

    @app.post("/api/projects/{pid}/multimodal/colsmol/index/{document_id}")
    async def multimodal_late_index(pid: str, document_id: str):
        from .multimodal_late import index_late_document

        store.get(pid, "document", document_id)

        def run():
            return index_late_document(store, pid, document_id, get_colsmol_encoder())

        return await run_visual(run)

    @app.post("/api/projects/{pid}/multimodal/retrieve")
    async def multimodal_retrieve(pid: str, data: MultimodalSearchInput):
        from .multimodal import search_pages

        store.project(pid)
        if data.mode == "colsmol":
            from .multimodal_late import search_late_pages

            if data.image_base64 is not None:
                raise ValueError("文档多向量检索需要文字问题，图片查询请使用视觉相似度模式。")

            def run_late():
                return search_late_pages(
                    store, pid, data.query, data.limit, get_colsmol_encoder(), data.document_ids
                )

            return await run_visual(run_late)

        def run():
            encoder = get_visual_encoder() if data.mode != "lexical" else None
            return search_pages(
                store, pid, data.query, data.image_base64, data.mode, data.limit, encoder, data.document_ids
            )

        return await run_visual(run)

    @app.get("/api/projects/{pid}/documents/{document_id}/pages/{page_number}/image")
    async def pdf_page_image(
        pid: str,
        document_id: str,
        page_number: int,
        pdf_sha256: str | None = Query(default=None, pattern=r"^[0-9a-f]{64}$"),
        image_sha256: str | None = Query(default=None, pattern=r"^[0-9a-f]{64}$"),
    ):
        from .multimodal import preview_page

        asset = store.pdf_asset(pid, document_id)
        if pdf_sha256 and (asset is None or not hmac.compare_digest(asset["sha256"], pdf_sha256)):
            raise HTTPException(409, "论文原件已变化，无法显示该历史回答引用的原页。")
        data = await asyncio.to_thread(preview_page, store, pid, document_id, page_number)
        if image_sha256 and not hmac.compare_digest(hashlib.sha256(data).hexdigest(), image_sha256):
            raise HTTPException(409, "页面图像已变化，无法显示该历史回答引用的原页。")
        return Response(content=data, media_type="image/png")

    @app.get("/api/projects/{pid}/documents/{document_id}/original")
    async def pdf_original(pid: str, document_id: str):
        from .multimodal import original_pdf

        data = await asyncio.to_thread(original_pdf, store, pid, document_id)
        return Response(
            content=data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="document-{document_id}.pdf"'},
        )

    @app.post("/api/projects/{pid}/retrieve/diagnose")
    async def diagnose_retrieval(pid: str, data: RetrievalDiagnosticInput):
        from .lexical_index import read_lexical
        from .local_embeddings import MODEL_ID
        from .long_text_embeddings import LONG_MODEL_ID
        from .retrieval import rank_pool
        from .semantic import retrieve_pool

        started = perf_counter()
        if data.year_from is not None and data.year_to is not None and data.year_from > data.year_to:
            raise ValueError("起始年份不能大于结束年份。")
        if data.document_ids is not None:
            if not data.document_ids or len(set(data.document_ids)) != len(data.document_ids):
                raise ValueError("请选择至少一篇资料，且不能重复选择。")
            for doc_id in data.document_ids:
                store.get(pid, "document", doc_id)
        if data.mode != "bm25" and text_retrieval.embedding is None:
            raise EmbeddingError("向量或混合检索诊断需要先配置 Embedding 服务；未执行词面替代。")
        documents = store.document_metadata(pid)
        selected_ids = {
            doc["id"]
            for doc in documents
            if (data.document_ids is None or doc["id"] in data.document_ids)
            and (data.year_from is None or (doc.get("year") is not None and doc["year"] >= data.year_from))
            and (data.year_to is None or (doc.get("year") is not None and doc["year"] <= data.year_to))
        }
        corpus = await asyncio.to_thread(read_lexical, store, pid, data.query, selected_ids)
        pool = await retrieve_pool(
            data.query,
            corpus,
            text_retrieval.embedding if data.mode != "bm25" else None,
            settings.data_dir / "embedding_cache",
            vector_index=text_retrieval.text_vectors,
        )
        results = rank_pool(pool, data.limit, data.mode)
        if data.mode == "bm25":
            for result in results:
                result["semantic_score"] = None
        warnings = [
            "诊断展示各路召回及融合，未应用轻量特征排序器。",
            "单次耗时包含向量查询和接口开销，仅供本次参考。",
        ]
        if data.mode != "bm25" and settings.embedding_model == MODEL_ID:
            warnings.append("本地 MiniLM 最多使用每段前 128 个 token（含特殊 token），后续文本不会进入向量。")
        if data.mode != "bm25" and settings.embedding_model == LONG_MODEL_ID:
            warnings.append("长文本向量由重叠窗口加权平均得到，结果可能稀释局部信息；效果需单独评测。")
        if (data.year_from is not None or data.year_to is not None) and any(
            doc.get("year") is None
            for doc in documents
            if data.document_ids is None or doc["id"] in data.document_ids
        ):
            warnings.append("年份未知的资料已被年份筛选排除。")
        if not corpus:
            warnings.append("筛选范围内没有可检索片段。")
        return dict(
            results=results,
            trace=dict(
                mode=data.mode,
                corpus_chunks=len(corpus),
                scored_unit="chunk",
                candidate_count=len(pool),
                document_count=len(selected_ids),
                elapsed_ms=round((perf_counter() - started) * 1000, 2),
                warnings=warnings,
            ),
        )

    @app.patch("/api/projects/{pid}/claims/{cid}")
    async def review(pid: str, cid: str, data: ClaimReview):
        with store.lock, store.connect() as conn:
            # SQLite acquires the write reservation before reading the snapshot,
            # so even another process using this database cannot insert an edit
            # between the token check and the atomic commit.
            conn.execute("BEGIN IMMEDIATE")
            context = review_context(store, pid, cid, connection=conn)
            if not hmac.compare_digest(data.expected_review_token, context["review_token"]):
                raise HTTPException(409, "主张或引用资料已变化，请重新加载并审阅后保存。")
            if data.status in ("supported", "partial", "contradicted") and (
                not context["sources"] or any(not s["citation_valid"] for s in context["sources"])
            ):
                raise HTTPException(422, "没有完整且可定位的原文，不能标记为有证据支持或反驳")
            before = context["claim"]
            result = {
                **before,
                "status": data.status,
                "reason": data.reason,
                "reviewed_by": "human",
                "updated_at": now(),
            }
            changes = [
                ("claim", result, cid),
                (
                    "audit",
                    {"action": "claim_reviewed", "entity_id": cid, "before": before, "after": result},
                    None,
                ),
            ]
            rows = conn.execute(
                "SELECT payload FROM records WHERE project_id=? AND kind=? ORDER BY created_at,rowid",
                (pid, "report"),
            ).fetchall()
            # Existing report bodies remain immutable snapshots; mark every
            # affected version in the same transaction as the human review.
            for row in rows:
                report = json.loads(row[0])
                if cid in report.get("metadata", {}).get("claim_ids", []):
                    metadata = {**report["metadata"], "review_state": "evidence_changed"}
                    changes.append(
                        ("report", {**report, "metadata": metadata, "updated_at": now()}, report["id"])
                    )
            return store.put_many_in_transaction(conn, pid, changes)[0]

    @app.get("/api/projects/{pid}/claims/{cid}/review-context")
    async def get_claim_review_context(pid: str, cid: str):
        return review_context(store, pid, cid)

    @app.post("/api/projects/{pid}/claims/{cid}/evidence-audits", status_code=201)
    async def audit_claim_evidence(pid: str, cid: str):
        result = await review_claim_evidence(store, model, pid, cid)
        return {**result, "current": True}

    @app.get("/api/projects/{pid}/claims/{cid}/evidence-audits")
    async def get_claim_evidence_audits(pid: str, cid: str):
        return list_claim_evidence_audits(store, pid, cid)

    @app.post("/api/projects/{pid}/memories", status_code=201)
    async def create_memory(pid: str, data: MemoryCreate):
        for source in data.source_ids:
            store.get(pid, "document", source)
        with store.lock:
            previous = store.get(pid, "memory", data.supersedes_id) if data.supersedes_id else None
            result = dict(
                **data.model_dump(), id=uid(), project_id=pid, status="active", version=1, created_at=now()
            )
            records = [("memory", result, result["id"])]
            if previous:
                records.append(
                    ("memory", {**previous, "status": "superseded", "updated_at": now()}, previous["id"])
                )
            records.append(
                (
                    "audit",
                    dict(action="memory_created", entity_id=result["id"], before=previous, after=result),
                    None,
                )
            )
            return store.put_many(pid, records)[0]

    @app.patch("/api/projects/{pid}/memories/{mid}")
    async def edit_memory(pid: str, mid: str, data: MemoryPatch):
        with store.lock:
            before = store.get(pid, "memory", mid)
            return store.audited_update(
                pid,
                "memory",
                mid,
                dict(**data.model_dump(exclude_none=True), version=before.get("version", 1) + 1),
                "memory_updated",
            )

    @app.delete("/api/projects/{pid}/memories/{mid}")
    async def delete_memory(pid: str, mid: str):
        store.audited_update(pid, "memory", mid, {"status": "superseded"}, "memory_archived")
        return {"ok": True}

    @app.patch("/api/projects/{pid}/reports/{rid}")
    async def edit_report(pid: str, rid: str, data: ReportPatch):
        with store.lock:
            previous = store.get(pid, "report", rid)
            version = max(r["version"] for r in store.list(pid, "report")) + 1
            result = store.put(
                pid,
                "report",
                dict(
                    title=data.title or previous["title"],
                    body=data.body,
                    version=version,
                    run_id=previous["run_id"],
                    metadata={
                        **previous["metadata"],
                        "parent_id": rid,
                        "review_state": "edited_requires_review",
                    },
                ),
            )
            store.audit(pid, "report_version_created", result["id"], previous, result)
            return result

    @app.get("/api/projects/{pid}/reports/{rid}/export")
    async def download_report(pid: str, rid: str, format: str = "md"):
        content, mime, filename = export_report(store.get(pid, "report", rid), format)
        return Response(
            content, media_type=mime, headers={"Content-Disposition": f'attachment; filename="{filename}"'}
        )

    @app.post("/api/projects/{pid}/compare", status_code=201)
    async def compare(pid: str, data: ComparisonInput):
        return await compare_documents(store, model, settings, pid, data)

    @app.get("/api/projects/{pid}/comparisons")
    async def comparisons(pid: str):
        return store.list(pid, "comparison")

    @app.get("/api/projects/{pid}/comparisons/{cid}")
    async def get_comparison(pid: str, cid: str):
        return store.get(pid, "comparison", cid)

    @app.post("/api/projects/{pid}/chat")
    async def chat(pid: str, data: ChatInput):
        from .multimodal import _read_page_rows

        history = store.conversation_history(pid, data.conversation_id)
        if local_answer is not None or (
            deepseek_vision_enabled() and await asyncio.to_thread(_read_page_rows, store, pid)
        ):
            from .visual_answer import (
                answer_from_sources,
                assert_sources_unchanged,
                prepare_sources,
            )

            retrieval = await unified_retrieve(pid, UnifiedSearchInput(query=data.message[:3000], limit=8))
            sources, images = await asyncio.to_thread(prepare_sources, store, pid, retrieval["results"])
            vision_model, vision_model_name = answer_backend(visual=True)
            documents = store.list(pid, "document")
            async with answer_device(vision_model):
                result = await answer_from_sources(
                    vision_model,
                    data.message,
                    sources,
                    images,
                    documents,
                    history=history,
                )
            await asyncio.to_thread(assert_sources_unchanged, store, pid, sources)
            result["answer_trace"]["model"] = vision_model_name
            result["answer_trace"]["retrieval"] = retrieval["trace"]
            if len(data.message) > 3000:
                result["answer_trace"]["retrieval"]["warnings"].append("检索使用了问题的前 3000 个字符。")
            store.save_chat(pid, data.conversation_id, data.message, result)
            return result
        chunks = await text_retrieval.retrieve(pid, data.message, 8)
        documents = store.list(pid, "document")
        by_document = {document["id"]: document for document in documents}
        chunks = [
            {
                **chunk,
                "source_kind": by_document[chunk["document_id"]]["kind"],
                "source_scope": source_scope(by_document[chunk["document_id"]]),
            }
            for chunk in chunks
            if chunk["document_id"] in by_document
        ]
        result = await model.structured(
            "基于原文回答课题问题。引用必须逐字摘录并绑定chunk_id。"
            "没有证据时明确回答资料不足，不能编造事实。历史对话仅供理解上下文。",
            dict(
                question=data.message,
                sources=chunks,
                history=history,
            ),
            AnswerOutput,
        )
        citations, errors = bind_evidence([e.model_dump() for e in result.evidence], chunks)
        answer = grounded_text(result.answer, documents)
        if errors:
            answer = "本次回答的引用未能全部通过原文定位校验，已停止展示未经核验的回答。请补充资料或换一种方式提问。"
            citations = []
            verification = dict(status="insufficient", reason="引用未通过原文定位校验。")
        elif not citations:
            answer = "当前课题资料不足以提供带原文依据的回答。请导入相关论文正文，或先用本地检索检查资料是否覆盖这个问题。"
            verification = dict(status="insufficient", reason="回答没有可定位的引用。")
        else:
            cited_ids = {citation["chunk_id"] for citation in citations}
            review = await model.structured(
                "独立核查回答中的事实陈述是否全部被已定位的引用和原文支持，关注数据、对象、条件和范围。"
                "引用存在不代表支持结论；任何无法核对的事实属于insufficient或partial，"
                "与原文冲突属于contradicted。supported只是模型判断，不是对科学真理的认证。",
                dict(
                    question=data.message,
                    answer=answer,
                    citations=citations,
                    sources=[chunk for chunk in chunks if chunk["id"] in cited_ids],
                ),
                AnswerReviewOutput,
            )
            verification = dict(status=review.status, reason=grounded_text(review.reason, documents))
            if review.status != "supported":
                answer = "本次回答未通过模型的证据支持检查，已隐藏原回答。请核对引用或补充资料后重试。"
        if any(by_document[citation["document_id"]]["kind"] == "abstract" for citation in citations):
            answer = "资料范围提示：部分引用来自论文摘要，不能视为已核查全文。\n\n" + answer
        result = dict(answer=answer, citations=citations, verification=verification)
        store.save_chat(pid, data.conversation_id, data.message, result)
        return result

    @app.post("/api/projects/{pid}/experiments", status_code=201)
    async def experiment(pid: str, data: ExperimentCreate):
        if len(json.dumps(data.model_dump(), ensure_ascii=False)) > 100000:
            raise HTTPException(413, "实验记录过大")
        return store.put(pid, "experiment", data.model_dump())

    @app.get("/api/projects/{pid}/audit")
    async def audit(pid: str):
        return dict(events=store.list(pid, "audit"))

    @app.get("/api/projects/{pid}/export")
    async def backup(pid: str, include_pdf: bool = True):
        payload = await workspace(pid)
        for conversation in payload["conversations"]:
            conversation.pop("pending_snapshot_id", None)
        with store.connect() as conn:
            total_bytes = conn.execute(
                "SELECT COALESCE(SUM(LENGTH(pdf)),0) FROM pdf_assets WHERE project_id=?", (pid,)
            ).fetchone()[0]
        if include_pdf and total_bytes > MAX_BACKUP_PDF_BYTES:
            raise ValueError("PDF 原件合计超过 100 MB；请逐份下载原件，并选择仅导出文字记录。")
        originals = []
        for document in payload["documents"] if include_pdf else []:
            asset = store.pdf_asset(pid, document["id"], include_data=True)
            if asset is None:
                continue
            if hashlib.sha256(asset["pdf"]).hexdigest() != asset["sha256"]:
                raise ValueError("PDF 原件校验失败，已停止备份。")
            originals.append(
                {
                    "document_id": document["id"],
                    "sha256": asset["sha256"],
                    "content_base64": base64.b64encode(asset["pdf"]).decode("ascii"),
                }
            )
        payload.update(
            schema_version=1,
            runs=store.list(pid, "run"),
            schedules=store.list(pid, "schedule"),
            audit=store.list(pid, "audit"),
            claim_evidence_audits=store.list(pid, "claim_evidence_audit"),
            pdf_originals=originals,
            pdf_originals_included=include_pdf,
            visual_index_note="视觉向量可重新建立，未包含在备份中。",
        )
        return Response(
            json.dumps(payload, ensure_ascii=False, indent=2),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="research-project-{pid}.json"'},
        )

    assets = settings.frontend_dir / "assets"
    if assets.is_dir():
        app.mount("/assets", StaticFiles(directory=assets), name="assets")

    @app.get("/{path:path}")
    async def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "接口不存在")
        index = settings.frontend_dir / "index.html"
        if not index.exists():
            return JSONResponse(
                {
                    "detail": "前端尚未构建。请在 frontend 执行 npm install 和 npm run build。",
                    "api_docs": "/docs",
                },
                status_code=503,
            )
        return FileResponse(index)

    return app
