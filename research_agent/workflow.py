import asyncio
import hashlib
import logging
import unicodedata
from typing import TypedDict

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from .db import NotFoundError, Store, now
from .evidence import bind_evidence, grounded_text, render_report, source_scope
from .lexical_index import read_lexical
from .llm import BudgetExceeded, ModelClient, ModelError
from .neural_ranker import NeuralRankerError
from .schemas import AnalysisOutput, PlanOutput, ReportOutput, ReviewOutput
from .semantic import AsyncEmbeddingClient, EmbeddingError, hybrid_retrieve
from .text_vectors import TextVectorIndex

logger = logging.getLogger(__name__)


class WorkflowError(RuntimeError):
    pass


class CancelledRun(RuntimeError):
    pass


class ResearchState(TypedDict, total=False):
    project_id: str
    run_id: str
    plan: dict
    chunks: list[dict]
    analysis: dict
    claims: list[dict]
    rounds: int
    draft: dict
    draft_claims: list[dict]
    pdf_attempts: int
    retrieval_queries: list[str]
    seen_chunk_ids: list[str]
    last_followup_new_count: int


def _query_key(query: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", query).casefold().split())


def add_document(
    store: Store,
    project_id: str,
    data: dict,
    *,
    pdf_data: bytes | None = None,
    pdf_pages: list[str] | None = None,
) -> dict:
    from .structured_chunks import section_chunks

    signature = hashlib.sha256(data["content"].encode("utf-8")).hexdigest()
    pdf_signature = hashlib.sha256(pdf_data).hexdigest() if pdf_data is not None else None
    if pdf_data is not None and (not isinstance(pdf_pages, list) or not pdf_pages):
        raise ValueError("保存 PDF 原件时必须提供完整的页面信息")
    with store.lock:
        for doc in store.list(project_id, "document"):
            if doc.get("metadata", {}).get("sha256") == signature:
                if pdf_data is None:
                    return doc
                asset = store.pdf_asset(project_id, doc["id"])
                if asset and asset["sha256"] == pdf_signature:
                    return doc
        from .db import uid

        document_id = uid()
        document = dict(
            title=data["title"],
            content=data["content"],
            url=data.get("url", ""),
            authors=data.get("authors", []),
            year=data.get("year"),
            kind=data.get("kind", "text"),
            metadata={
                **data.get("metadata", {}),
                "sha256": signature,
                "pdf_original_available": pdf_data is not None,
            },
        )
        chunks = section_chunks(document["content"], document["kind"], document["metadata"])
        if not chunks and pdf_data is None:
            raise ValueError("资料没有可检索的正文")
        records = [("document", document, document_id)]
        for i, chunk in enumerate(chunks):
            records.append(
                (
                    "chunk",
                    dict(document_id=document_id, title=document["title"], **chunk),
                    f"{document_id}-{i}",
                )
            )
        if pdf_data is None:
            return store.put_many(project_id, records)[0]
        with store.connect() as conn:
            result = store.put_many_in_transaction(conn, project_id, records)[0]
            conn.execute(
                "INSERT INTO pdf_assets VALUES (?,?,?,?,?)",
                (project_id, document_id, pdf_signature, pdf_data, len(pdf_pages)),
            )
            conn.executemany(
                "INSERT INTO pdf_pages VALUES (?,?,?,?)",
                [(project_id, document_id, index, text) for index, text in enumerate(pdf_pages, 1)],
            )
            return result


class ResearchEngine:
    def __init__(self, store: Store, model: ModelClient, settings):
        self.store, self.model, self.settings = store, model, settings
        self.tasks: dict[str, asyncio.Task] = {}
        self.semaphore = asyncio.Semaphore(settings.max_concurrent_runs)
        self.text_vectors = TextVectorIndex(store)
        self.embedding = (
            AsyncEmbeddingClient(
                settings.embedding_base_url,
                settings.embedding_model,
                settings.embedding_api_key.get_secret_value(),
            )
            if settings.embedding_base_url and settings.embedding_model
            else None
        )

    async def index_document_text(self, project_id, document_id):
        if self.embedding is None:
            return
        chunks = await asyncio.to_thread(self.store.document_chunks, project_id, document_id)
        try:
            await self.text_vectors.ensure(project_id, chunks, self.embedding)
        except EmbeddingError as exc:
            # The document is already durable. A later semantic query can retry the missing batches.
            logger.warning("资料向量暂未完成入库：%s", exc)

    async def retrieve(self, project_id, query, limit=8, *, skip_cross_encoder=False):
        text_reranker = not skip_cross_encoder and bool(
            self.settings.cross_encoder_url or self.settings.cross_encoder_path
        )
        chunks, snapshot = await asyncio.to_thread(read_lexical, self.store, project_id, query)
        candidates = await hybrid_retrieve(
            query,
            chunks,
            self.embedding,
            limit=100,
            cache_dir=self.settings.data_dir / "embedding_cache",
            ranker_path=(self.settings.ranker_path or None) if self.embedding is None else None,
            snapshot=snapshot,
            vector_index=self.text_vectors,
            project_id=project_id,
        )
        if candidates and self.embedding is not None and not (text_reranker or skip_cross_encoder):
            raise NeuralRankerError("文字混合检索需要配置 BGE 重排服务或本地模型。")
        if text_reranker and self.settings.cross_encoder_url and candidates:
            from .neural_ranker import rerank_remote

            candidates = candidates[: max(30, limit * 4)]
            candidates = await asyncio.to_thread(
                rerank_remote,
                query,
                candidates,
                self.settings.cross_encoder_url,
                self.settings.cross_encoder_token.get_secret_value(),
                len(candidates),
            )
        elif text_reranker and self.settings.cross_encoder_path and candidates:
            from .neural_ranker import rerank_local

            candidates = candidates[: max(30, limit * 4)]
            candidates = await asyncio.to_thread(
                rerank_local,
                query,
                candidates,
                self.settings.cross_encoder_path,
                len(candidates),
                self.settings.cross_encoder_device,
            )
        return candidates[:limit]

    def gate(self, state: ResearchState):
        run = self.store.get(state["project_id"], "run", state["run_id"])
        if run["status"] == "cancelled":
            raise CancelledRun()
        if run["status"] == "paused":
            interrupt({"reason": "任务已暂停，可从此检查点继续"})

    def event(self, state, stage, message, **fields):
        return self.store.event(state["project_id"], state["run_id"], stage, message, **fields)

    def reserve(self, state):
        with self.store.lock:
            run = self.store.get(state["project_id"], "run", state["run_id"])
            if run["status"] == "cancelled":
                raise CancelledRun()
            if run["model_calls"] >= run["max_model_calls"]:
                raise BudgetExceeded(
                    "已达到模型调用预算；任务检查点和已有证据已保存。可创建更高预算的新任务。"
                )
            self.store.update(
                state["project_id"], "run", state["run_id"], {"model_calls": run["model_calls"] + 1}
            )

    def usage(self, state, tokens):
        with self.store.lock:
            run = self.store.get(state["project_id"], "run", state["run_id"])
            self.store.update(
                state["project_id"], "run", state["run_id"], {"tokens_used": run["tokens_used"] + tokens}
            )

    async def ask(self, state, task, data, schema):
        return (
            await self.model.structured(
                task, data, schema, lambda: self.reserve(state), lambda n: self.usage(state, n)
            )
        ).model_dump()

    def memories(self, project_id, question):
        from .retrieval import rank_chunks

        records = [m for m in self.store.list(project_id, "memory") if m["status"] == "active"]
        candidates = [
            dict(id=m["id"], document_id=m["id"], title=m["kind"], text=m["content"], locator=m["created_at"])
            for m in records
        ]
        relevant = rank_chunks(question, candidates, limit=10)
        return [
            dict(id=m["id"], kind=m["title"], content=m["text"], updated_at=m["locator"]) for m in relevant
        ]

    async def plan(self, state):
        self.gate(state)
        project = self.store.project(state["project_id"])
        run = self.store.get(state["project_id"], "run", state["run_id"])
        self.event(state, "planning", "整理课题目标、已确认记忆与研究问题。")
        reports = self.store.list(state["project_id"], "report")
        data = dict(
            question=run["question"],
            scope=project["scope"],
            mode=run["mode"],
            memory=self.memories(project["id"], run["question"]),
            previous_report=reports[-1]["body"][:10000] if reports and run["mode"] == "update" else "",
        )
        output = await self.ask(
            state,
            "拟定具体研究问题和最多四个检索查询。更新模式重点核对新旧结论；实验模式制定可验证方案。",
            data,
            PlanOutput,
        )
        self.event(state, "planning", "研究计划已保存。", plan=output["questions"])
        return dict(plan=output, rounds=0)

    async def gather(self, state):
        from .sources import SourceError, fetch_document, search_papers

        self.gate(state)
        project_id = state["project_id"]
        run = self.store.get(project_id, "run", state["run_id"])
        round_number = state.get("rounds", 0) + 1
        pdf_attempts = state.get("pdf_attempts", 0)
        queries = state["plan"]["queries"] or [run["question"]]
        if round_number > 1:
            queries = [state["analysis"]["follow_up_query"]]
        self.event(
            state,
            "retrieving",
            "检索本课题资料并保留原文位置。" if round_number == 1 else "根据选定策略进行一次补充检索。",
        )
        if run["allow_web"]:
            # Bound remote calls independently of language-model calls.
            for query in queries[:2]:
                self.gate(state)
                try:
                    results = await search_papers(
                        query,
                        limit=min(run["max_sources"], 8),
                        api_key=self.settings.search_api_key.get_secret_value(),
                    )
                    imported = 0
                    full_texts = 0
                    for result in results:
                        url = result.get("url", "")
                        if (
                            result.get("provider") == "arXiv"
                            and url.startswith("https://arxiv.org/abs/")
                            and pdf_attempts < self.settings.max_auto_pdfs
                        ):
                            pdf_url = url.replace("/abs/", "/pdf/", 1)
                            existing = any(
                                d["url"] == pdf_url for d in self.store.list(project_id, "document")
                            )
                            if existing:
                                continue
                            pdf_attempts += 1
                            self.gate(state)
                            try:
                                parsed = await fetch_document(pdf_url)
                                if parsed.kind == "pdf":
                                    document = add_document(
                                        self.store,
                                        project_id,
                                        dict(
                                            title=result["title"],
                                            content=parsed.content,
                                            url=pdf_url,
                                            authors=result.get("authors", []),
                                            year=result.get("year"),
                                            kind="pdf",
                                            metadata={
                                                **parsed.metadata,
                                                "provider": "arXiv",
                                                "doi": result.get("doi", ""),
                                                "paper_url": url,
                                            },
                                        ),
                                        pdf_data=parsed.pdf_data,
                                        pdf_pages=parsed.pdf_pages,
                                    )
                                    await self.index_document_text(project_id, document["id"])
                                    full_texts += 1
                                    continue
                            except SourceError:
                                self.event(
                                    state, "retrieving", "一篇公开 PDF 未能获取或解析，将明确按摘要处理。"
                                )
                        if not result.get("abstract", "").strip():
                            continue
                        document = add_document(
                            self.store,
                            project_id,
                            dict(
                                title=result["title"],
                                content=result["abstract"],
                                url=result["url"],
                                authors=result.get("authors", []),
                                year=result.get("year"),
                                kind="abstract",
                                metadata={
                                    "doi": result.get("doi", ""),
                                    "access": "abstract_only",
                                    "provider": result.get("provider", "academic_search"),
                                },
                            ),
                        )
                        await self.index_document_text(project_id, document["id"])
                        imported += 1
                    self.event(
                        state,
                        "retrieving",
                        f"学术检索返回 {len(results)} 条，导入 {full_texts} 份 PDF 和 {imported} 份摘要；摘要不代表已阅读全文。",
                    )
                except (ValueError, RuntimeError) as exc:
                    self.event(state, "retrieving", "外部学术检索暂不可用，继续检查本地已导入资料。")
                    logger.info("Academic search unavailable: %s", type(exc).__name__)
        if not self.store.list(project_id, "chunk"):
            raise WorkflowError("未找到可用正文或摘要。请先导入资料，或配置可访问的学术检索后恢复任务。")
        selected: dict[str, dict] = {}
        document_ids: set[str] = set()
        previous = state.get("chunks", []) if round_number > 1 else []
        previous_ids = {chunk["id"] for chunk in previous}
        seen_ids = set(state.get("seen_chunk_ids", [])) | previous_ids

        def select(chunk):
            if len(selected) >= 20 or chunk["id"] in selected:
                return
            if chunk["document_id"] not in document_ids and len(document_ids) >= run["max_sources"]:
                return
            document_ids.add(chunk["document_id"])
            selected[chunk["id"]] = chunk

        candidates = (
            queries if round_number > 1 else [run["question"], *queries, *state["plan"]["questions"]][:8]
        )
        attempted = list(state.get("retrieval_queries", []))
        seen = {_query_key(query) for query in attempted}
        follow_up_chunks = []
        for query in candidates:
            key = _query_key(query)
            if not key or key in seen:
                continue
            seen.add(key)
            attempted.append(query)
            found = await self.retrieve(project_id, query, limit=5)
            if round_number > 1:
                follow_up_chunks.extend(found)
            else:
                for chunk in found:
                    select(chunk)
            if round_number == 1 and len(selected) >= 20:
                break
        replaced_source = False
        if previous and run.get("max_followups", 1) > 1:
            # Previously evicted evidence is not new. Do not let it evict the
            # current sources or displace the evidence backing the prior analysis.
            follow_up_chunks = [
                chunk
                for chunk in follow_up_chunks
                if chunk["id"] not in seen_ids or chunk["id"] in previous_ids
            ]
        if previous:
            previous_documents = {chunk["document_id"] for chunk in previous}
            novel = [chunk for chunk in follow_up_chunks if chunk["id"] not in previous_ids]
            same_source_novel = any(chunk["document_id"] in previous_documents for chunk in novel)
            new_source = next(
                (c["document_id"] for c in novel if c["document_id"] not in previous_documents), None
            )
            retained = previous
            if new_source and not same_source_novel and len(previous_documents) >= run["max_sources"]:
                # A new paper needs a document slot as well as a chunk slot. Evict the
                # least represented old source; the max_sources=1 case necessarily swaps it.
                counts = {
                    doc_id: sum(c["document_id"] == doc_id for c in previous) for doc_id in previous_documents
                }
                evicted = min(counts, key=lambda doc_id: (counts[doc_id], doc_id))
                retained = [chunk for chunk in previous if chunk["document_id"] != evicted]
                replaced_source = True
            # Reserve up to five slots for follow-up while retaining earlier evidence.
            for chunk in retained[:15]:
                select(chunk)
            for chunk in follow_up_chunks:
                select(chunk)
            for chunk in retained[15:]:
                select(chunk)
        if not selected:
            raise WorkflowError("没有检索到相关段落，请补充资料或调整研究问题。")
        new_count = sum(chunk_id not in seen_ids for chunk_id in selected)
        self.event(
            state,
            "retrieving",
            f"选取 {len(selected)} 个原文片段，来自 {len(document_ids)} 份资料。"
            + (f" 补检新增 {new_count} 个片段。" if round_number > 1 else "")
            + (" 已按来源上限替换部分旧来源。" if replaced_source else ""),
            new_evidence_count=new_count if round_number > 1 else len(selected),
        )
        return dict(
            chunks=list(selected.values()),
            rounds=round_number,
            pdf_attempts=pdf_attempts,
            retrieval_queries=attempted,
            seen_chunk_ids=sorted(seen_ids | set(selected)),
            last_followup_new_count=new_count if round_number > 1 else -1,
        )

    async def analyze(self, state):
        self.gate(state)
        run = self.store.get(state["project_id"], "run", state["run_id"])
        self.event(state, "analyzing", "提取具体主张与可定位的原文证据，识别缺口。")
        docs = self.store.list(state["project_id"], "document")
        kinds = {d["id"]: d["kind"] for d in docs}
        scopes = {d["id"]: {"description": source_scope(d), **d.get("metadata", {})} for d in docs}
        payload = dict(
            question=run["question"],
            questions=state["plan"]["questions"],
            sources=[
                {
                    **c,
                    "source_kind": kinds.get(c["document_id"], "text"),
                    "source_scope": scopes.get(c["document_id"], {}),
                }
                for c in state["chunks"]
            ],
            confirmed_memory=self.memories(project_id=state["project_id"], question=run["question"]),
            previous_gaps=state.get("analysis", {}).get("gaps", []),
        )
        output = await self.ask(
            state,
            "按问题相关性提取最多12条可核查主张，优先保留回答问题所需结论及其适用条件。"
            "每条引用只能使用给出的chunk_id，quote必须逐字摘录支持该主张的最短连续原文；"
            "避免重复和大段原文，但不能因精简而省略关键限定条件。"
            "资料未涉及的问题列入gaps；可以给出一个用于进一步核查的follow_up_query，"
            "是否执行补检由程序的策略和预算决定。不要把提议写成实验结果。"
            "如新证据与confirmed_memory冲突，memory_conflicts记录{memory_id,claim_index,reason}；不要擅自改写记忆。",
            payload,
            AnalysisOutput,
        )
        return dict(analysis=output)

    def after_analysis(self, state):
        run = self.store.get(state["project_id"], "run", state["run_id"])
        analysis = state["analysis"]
        proposed = analysis.get("follow_up_query", "")
        follow_up = _query_key(proposed) if isinstance(proposed, str) else ""
        gaps = analysis.get("gaps")
        # Older checkpoints and direct integrations may predate the gaps field.
        # Keep their historical query-based behavior, but explicitly identify it.
        legacy_gaps = "gaps" not in analysis
        usable_gaps = [g for g in gaps if isinstance(g, str) and g.strip()] if isinstance(gaps, list) else []
        # Older checkpoints predate retrieval_queries; derive their first-round queries.
        attempted = state.get("retrieval_queries")
        if attempted is None:
            attempted = [run["question"], *state["plan"]["queries"], *state["plan"]["questions"]]
        remaining = max(0, run["max_model_calls"] - run["model_calls"])
        strategy = run.get("followup_strategy", "gap_driven")
        if strategy not in {"gap_driven", "query_driven", "never"}:
            raise WorkflowError("任务的补检策略无效，已停止执行。")
        if strategy == "never":
            reason, message = "policy_never", "当前策略不进行补检，直接进入证据核验。"
        elif state["rounds"] >= 1 + run.get("max_followups", 1):
            reason, message = "round_limit", "已达到补检轮次上限，停止补检并进入证据核验。"
        elif strategy == "gap_driven" and not legacy_gaps and not usable_gaps:
            reason, message = "no_gap", "分析结果没有列出有效证据缺口，停止补检并进入证据核验。"
        elif not follow_up or not any(char.isalnum() for char in follow_up):
            reason, message = "invalid_query", "没有有效的补检查询，停止补检并进入证据核验。"
        elif follow_up in {_query_key(query) for query in attempted if isinstance(query, str)}:
            reason, message = "duplicate_query", "补检查询与已尝试查询重复，停止补检并进入证据核验。"
        elif remaining < 5:
            reason, message = "insufficient_budget", "剩余模型调用预算不足以补检并完成核验写作，停止补检。"
        elif strategy == "query_driven":
            reason, message = "suggested_query", "模型给出新的补充查询且预算充足，将进行一次补检。"
        else:
            reason = "legacy_followup" if legacy_gaps else "evidence_gap"
            message = (
                "旧任务没有单独记录证据缺口，按原有查询策略执行一次补检。"
                if legacy_gaps
                else "发现待核实的证据缺口，且查询未重复、预算充足，将进行一次补检。"
            )
        action = "gather" if reason in {"evidence_gap", "legacy_followup", "suggested_query"} else "verify"
        signature = hashlib.sha256(
            f"{state['rounds']}\0{follow_up}\0{strategy}\0{reason}\0{remaining}\0{len(usable_gaps)}".encode(
                "utf-8"
            )
        ).hexdigest()
        legacy_signature = hashlib.sha256(
            f"{state['rounds']}\0{follow_up}\0{reason}\0{remaining}\0{len(usable_gaps)}".encode("utf-8")
        ).hexdigest()
        existing = run.get("followup_decisions", [])
        # The graph may rerun its conditional edge after interruption. Persist
        # each decision once; legacy signatures were written before strategies
        # existed and therefore correspond only to the default gap-driven policy.
        already_recorded = any(
            entry.get("id") == signature
            or (strategy == "gap_driven" and "strategy" not in entry and entry.get("id") == legacy_signature)
            for entry in existing
            if isinstance(entry, dict)
        )
        if not already_recorded:
            decision = {
                "id": signature,
                "round": state["rounds"],
                "action": action,
                "strategy": strategy,
                "reason": reason,
                "gap_count": len(usable_gaps),
                "remaining_model_calls": remaining,
            }
            self.event(state, "analyzing", message, followup_decisions=[*existing, decision][-20:])
        return action

    def after_gather(self, state):
        """Stop multi-round work before another model call if no unseen chunk was retained."""
        run = self.store.get(state["project_id"], "run", state["run_id"])
        if (
            run.get("max_followups", 1) > 1
            and state.get("rounds", 0) > 1
            and state.get("last_followup_new_count") == 0
            and state.get("analysis") is not None
        ):
            remaining = max(0, run["max_model_calls"] - run["model_calls"])
            strategy = run.get("followup_strategy", "gap_driven")
            signature = hashlib.sha256(
                f"no_new_evidence\0{state['rounds']}\0{remaining}\0{strategy}".encode("utf-8")
            ).hexdigest()
            existing = run.get("followup_decisions", [])
            if not any(isinstance(item, dict) and item.get("id") == signature for item in existing):
                gaps = state["analysis"].get("gaps")
                decision = {
                    "id": signature,
                    "round": state["rounds"],
                    "action": "verify",
                    "strategy": strategy,
                    "reason": "no_new_evidence",
                    "gap_count": sum(isinstance(item, str) and bool(item.strip()) for item in gaps)
                    if isinstance(gaps, list)
                    else 0,
                    "remaining_model_calls": remaining,
                    "new_evidence_count": 0,
                }
                self.event(
                    state,
                    "retrieving",
                    "本轮补检没有保留此前未见的片段，停止补检并进入证据核验。",
                    followup_decisions=[*existing, decision][-20:],
                )
            return "verify"
        return "analyze"

    async def verify(self, state):
        self.gate(state)
        self.event(state, "verifying", "逐条检查引用是否存在，并评估原文与结论的支持关系。")
        validated = []
        for claim in state["analysis"]["claims"]:
            evidence, errors = bind_evidence(claim["evidence"], state["chunks"])
            validated.append(dict(text=claim["text"], evidence=evidence, provenance_errors=errors))
        output = await self.ask(
            state,
            "分别审查每条主张。检查引用原文的适用条件、实验对象、指标和表述范围。"
            "supported表示原文支持该表述，不表示证明科学真理。无可定位证据必须insufficient。"
            "claim_index从0开始，全部主张恰好审阅一次。",
            dict(claims=validated),
            ReviewOutput,
        )
        verdicts = {v["claim_index"]: v for v in output["verdicts"]}
        pending = []
        for index, claim in enumerate(validated):
            verdict = verdicts.get(index, {"status": "unreviewed", "reason": "模型未返回此主张的核验结果。"})
            if not claim["evidence"]:
                verdict = dict(status="insufficient", reason="没有通过原文定位校验的引用。")
            elif claim["provenance_errors"]:
                verdict = dict(status="insufficient", reason="部分引用未通过定位校验，需补充或人工审查。")
            result = dict(
                run_id=state["run_id"],
                text=grounded_text(claim["text"], self.store.list(state["project_id"], "document")),
                status=verdict["status"],
                reason=grounded_text(verdict["reason"], self.store.list(state["project_id"], "document")),
                evidence=claim["evidence"],
                reviewed_by="model",
            )
            record_id = f"{state['run_id']}-claim-{index}"
            pending.append((record_id, result))
        # Human review can be committed by another Store instance/process. Lock
        # at SQLite level before checking and retain the same connection until
        # the model results have been saved; an in-process lock alone is not enough.
        claims = []
        with self.store.lock, self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            for record_id, result in pending:
                try:
                    existing = self.store.get_in_transaction(conn, state["project_id"], "claim", record_id)
                except NotFoundError:
                    existing = None
                if existing and existing.get("reviewed_by") == "human":
                    claims.append(existing)
                else:
                    claims.append(
                        self.store.put_many_in_transaction(
                            conn, state["project_id"], [("claim", result, record_id)]
                        )[0]
                    )
        return dict(claims=claims)

    async def write(self, state):
        self.gate(state)
        run = self.store.get(state["project_id"], "run", state["run_id"])
        self.event(state, "writing", "生成报告，区分有依据的结论、争议和待验证假设。")
        documents = self.store.list(state["project_id"], "document")
        reports = self.store.list(state["project_id"], "report")
        current_claims = [self.store.get(state["project_id"], "claim", c["id"]) for c in state["claims"]]
        output = await self.ask(
            state,
            "生成中文研究报告的结构化章节。事实结论只能依据已核验主张，段落绑定claim_indices。"
            "证据不足必须保留不确定性。实验模式包含假设、基线、控制变量、指标、消融及结果解释边界，"
            "明确实验尚未执行。更新模式说明哪些结论有新增依据。禁止自造引用、URL、性能数字。",
            dict(
                question=run["question"],
                mode=run["mode"],
                claims=current_claims,
                gaps=state["analysis"]["gaps"],
                memory=self.memories(state["project_id"], run["question"]),
                previous_report=reports[-1]["body"][:10000] if reports and run["mode"] == "update" else "",
                source_scope=[dict(title=d["title"], kind=d["kind"]) for d in documents],
            ),
            ReportOutput,
        )
        return dict(draft=output, draft_claims=current_claims)

    async def finish(self, state):
        self.gate(state)
        project_id, run_id = state["project_id"], state["run_id"]
        with self.store.lock, self.store.connect() as conn:
            # Serialize claim snapshot + report publication with cross-process
            # human review; no model call occurs inside this transaction.
            conn.execute("BEGIN IMMEDIATE")
            run = self.store.get_in_transaction(conn, project_id, "run", run_id)
            current_claims = [
                self.store.get_in_transaction(conn, project_id, "claim", c["id"]) for c in state["claims"]
            ]
            changed_during_writing = current_claims != state.get("draft_claims", state["claims"])
            used = {chunk["document_id"] for chunk in state["chunks"]}
            documents = [d for d in self.store.list(project_id, "document") if d["id"] in used]
            body = render_report(state["draft"], current_claims, documents, run["mode"])
            if changed_during_writing:
                body = "> 生成期间证据审核发生变化。下方证据状态已更新，报告正文需要重新复核。\n\n" + body
            reports = self.store.list(project_id, "report")
            report_id = f"{run_id}-report"
            previous = next((r for r in reports if r["id"] == report_id), None)
            version = previous["version"] if previous else max([r["version"] for r in reports], default=0) + 1
            report = dict(
                run_id=run_id,
                title=state["draft"]["title"],
                body=body,
                version=version,
                metadata={
                    "claim_ids": [c["id"] for c in state["claims"]],
                    "source_ids": sorted(used),
                    "review_state": "evidence_changed" if changed_during_writing else "model_assisted",
                    "mode": run["mode"],
                    "gaps": state["analysis"]["gaps"],
                },
            )
            self.store.put_many_in_transaction(conn, project_id, [("report", report, report_id)])
            for index, claim in enumerate(current_claims):
                record_id = f"{run_id}-memory-{index}"
                try:
                    self.store.get_in_transaction(conn, project_id, "memory", record_id)
                    continue
                except NotFoundError:
                    pass
                valid_ids = {
                    m["id"] for m in self.store.list(project_id, "memory") if m["status"] == "active"
                }
                conflicts = [
                    dict(memory_id=c["memory_id"], reason=str(c.get("reason", "待复核"))[:2000])
                    for c in state["analysis"].get("memory_conflicts", [])
                    if isinstance(c, dict)
                    and c.get("memory_id") in valid_ids
                    and c.get("claim_index") == index
                ]
                memory = dict(
                    kind="finding",
                    content=claim["text"],
                    status="proposed",
                    source_ids=list({e["document_id"] for e in claim["evidence"]}),
                    supersedes_id=None,
                    conflicts=conflicts,
                )
                self.store.put_many_in_transaction(conn, project_id, [("memory", memory, record_id)])
        with self.store.lock:
            self.event(
                state,
                "completed",
                "报告已保存；新结论作为待确认记忆保留，未覆盖用户已确认的决定。",
                status="completed",
                report_id=report_id,
                error=None,
            )
            self.store.update_project(project_id, {})
        return {}

    def graph(self, checkpointer):
        builder = StateGraph(ResearchState)
        for name in ("plan", "gather", "analyze", "verify", "write", "finish"):
            builder.add_node(name, getattr(self, name))
        builder.add_edge(START, "plan")
        builder.add_edge("plan", "gather")
        builder.add_conditional_edges("gather", self.after_gather, {"analyze": "analyze", "verify": "verify"})
        builder.add_conditional_edges(
            "analyze", self.after_analysis, {"gather": "gather", "verify": "verify"}
        )
        builder.add_edge("verify", "write")
        builder.add_edge("write", "finish")
        builder.add_edge("finish", END)
        return builder.compile(checkpointer=checkpointer)

    def launch(self, project_id, run_id):
        if run_id in self.tasks and not self.tasks[run_id].done():
            return
        task = asyncio.create_task(self.execute(project_id, run_id))
        self.tasks[run_id] = task

        def cleanup(done):
            if self.tasks.get(run_id) is done:
                self.tasks.pop(run_id, None)

        task.add_done_callback(cleanup)

    async def execute(self, project_id, run_id):
        async with self.semaphore:
            state = dict(project_id=project_id, run_id=run_id)
            run = self.store.get(project_id, "run", run_id)
            if run["status"] not in ("queued", "running"):
                return
            self.store.update(project_id, "run", run_id, {"status": "running", "error": None})
            try:
                async with AsyncSqliteSaver.from_conn_string(
                    str(self.settings.data_dir / "checkpoints.sqlite")
                ) as saver:
                    graph = self.graph(saver)
                    config = {"configurable": {"thread_id": run_id}, "recursion_limit": 30}
                    snapshot = await graph.aget_state(config)
                    if snapshot.values:
                        interrupted = any(task.interrupts for task in snapshot.tasks)
                        initial = Command(resume=True) if interrupted else None
                    else:
                        initial = state
                    await graph.ainvoke(initial, config)
            except CancelledRun:
                return
            except asyncio.CancelledError:
                current = self.store.get(project_id, "run", run_id)
                if current["status"] not in ("completed", "cancelled"):
                    self.event(state, current["stage"], "服务停止，检查点已保留。", status="paused")
                raise
            except (ModelError, WorkflowError, EmbeddingError, NeuralRankerError, ValueError) as exc:
                current = self.store.get(project_id, "run", run_id)
                if current["status"] != "cancelled":
                    self.event(state, current["stage"], str(exc), status="failed", error=str(exc))
            except Exception as exc:
                logger.error("Research run failed (%s), run=%s", type(exc).__name__, run_id)
                current = self.store.get(project_id, "run", run_id)
                if current["status"] != "cancelled":
                    self.event(
                        state,
                        current["stage"],
                        "内部任务失败，检查点已保留，请检查服务日志。",
                        status="failed",
                        error="内部任务异常；已有资料和证据保留。",
                    )

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


def new_run(store, project_id, data):
    store.project(project_id)
    strategy = data.get("followup_strategy", "gap_driven")
    if strategy not in {"gap_driven", "query_driven", "never"}:
        raise ValueError("任务的补检策略无效")
    max_followups = data.get("max_followups", 1)
    if type(max_followups) is not int or not 0 <= max_followups <= 3:
        raise ValueError("补检轮次须为 0 至 3")
    data = {**data, "followup_strategy": strategy, "max_followups": max_followups}
    return store.put(
        project_id,
        "run",
        dict(
            **data,
            status="queued",
            stage="queued",
            model_calls=0,
            tokens_used=0,
            error=None,
            updated_at=now(),
            plan=[],
            events=[],
            report_id=None,
        ),
    )
