# RAG API 契约

Base `/api`. JSON UTF-8. All IDs are strings. All times are ISO UTC. Error responses `{detail: string}`. Auth is optional local bearer token set in env; browser stores token in sessionStorage. No API secrets returned by server. CORS localhost only. Frontend served from `frontend/dist` by backend in production.

GET /health -> {status,version}
GET /settings -> {model_configured,visual_answer_configured,model_name,model_base_url,search_provider,search_configured,embedding_model,embedding_note,ranker_loaded,api_token_required,capabilities:{...}} (no secrets). The pinned local model reports its 128-token truncation limit, while its separate long-text mode discloses window pooling; an empty note is not a guarantee that another model has no limit.
`POST /settings/model-check` 默认检测主模型，指定 `?target=local` 则仅检测本地回答模型。未配置本地模型时返回 503，不会转发至主模型。用户主动检测时只发送固定测试内容，含重试最多两次，主模型可能计费。成功返回 `{status:'ok',model_calls,reported_tokens,elapsed_ms}`，仅验证连接和 JSON 兼容性。

Model output with `finish_reason=length` is discarded and, on the first attempt only, can be regenerated once with a compactness instruction; the retry shares the existing two-attempt limit, consumes a model call and reported tokens, and respects caller budget. Partial content is never accepted. Optional server-side `RESEARCH_MODEL_DEEPSEEK_THINKING=default|enabled|disabled` defaults to `default` (no provider-specific field); non-default values only work with the official `https://api.deepseek.com` endpoint and affect all main-model calls. Disabling thinking can change output quality and is not a guarantee of successful generation.
GET /projects -> Project[]
POST /projects {title,question,scope?} -> Project
PATCH /projects/{id} {title?,question?,scope?,archived?} -> Project
GET /projects/{id}/workspace -> {project,documents,claims,memories,reports,experiments,messages,comparisons}
POST /demo -> {project_id} (explicit sample only; generated teaching fixture labelled 示例 throughout)

Project {id,title,question,scope,archived,created_at,updated_at}
Document {id,project_id,title,url,authors:string[],year:number|null,kind: 'text'|'pdf'|'docx'|'web'|'abstract',content,created_at,metadata:object}
POST /projects/{id}/documents {title,content,url?,authors?:string[],year?:number,kind?} -> Document
POST /projects/{id}/documents/upload multipart file -> Document
POST /projects/{id}/documents/import {url} -> Document
POST /projects/{id}/search {query,limit?:number} -> {results:[{title,url,authors,year,abstract,doi}],provider}
POST /projects/{id}/retrieve {query,limit?:number} -> {results:[{id,document_id,title,text,locator,score}]}
POST /projects/{id}/retrieve/diagnose {query,limit?,mode:'bm25'|'vector'|'rrf',document_ids?:string[],year_from?:number,year_to?:number} -> {results,trace:{mode,corpus_chunks,scored_unit:'chunk',candidate_count,document_count,elapsed_ms,warnings}}. Document IDs must belong to the current project, and year boundaries are inclusive; unknown publication years are excluded when a year filter is used. Vector/RRF require configured Embedding; failures never silently fall back. Diagnostics show channel candidates and fusion, without the configured learned reranker. Timing includes embedding API and SQLite lookup overhead.

Claim {id,project_id,run_id,text,status:'supported'|'partial'|'contradicted'|'insufficient'|'unreviewed',reason,evidence:[{document_id,chunk_id,quote,locator}],reviewed_by:'model'|'human'|'none',created_at}
Newly bound evidence optionally includes `chunk_span:{start,end,offset_basis:'unicode_codepoints_0based_half_open',match_count}`. Offsets refer to the stored chunk text, not PDF pixel coordinates. The returned quote is the exact source substring; `match_count > 1` means the excerpt occurs multiple times and the first match is identified. Existing saved evidence can omit the field.
GET /projects/{id}/claims/{cid}/review-context -> {claim,review_token,sources:[{evidence_index,evidence,available,citation_valid,title,source_scope,full_chunk_text,position_ambiguous}]}. Claim, citations and sources are captured from one SQLite read transaction; the human review UI must present this returned snapshot, not an older workspace claim with a newer token. `review_token` is a SHA-256 optimistic-concurrency token, not proof of identity or reading.
PATCH /projects/{id}/claims/{cid} {status,reason,expected_review_token} -> Claim. Send the token from the context actually shown when review began. The server starts a SQLite write transaction before rechecking claim, evidence and source; changed content or a competing review returns HTTP 409 without saving, and missing token returns 422. Claim correction, audit entry, and stale markers on all affected report versions commit or roll back together. Supported/partial/contradicted require all evidence to remain locatable; insufficient remains available without evidence. This intentionally rejects legacy callers without a token to prevent silently binding a human decision to changed content. SQLite locking protects cooperating connections and processes; direct filesystem modification that bypasses SQLite locks is outside the guarantee.
POST /projects/{id}/claims/{cid}/evidence-audits -> EvidenceAudit (explicit model call, up to one retry; may incur charges). Validates each saved citation's project, source, locator, exact quote and, when available, Unicode span; includes the full cited chunk as model context. Model judgments do not change the claim or an existing human review. All evidence indices must be covered exactly once or the result fails closed; source changes during the call prevent publication.
GET /projects/{id}/claims/{cid}/evidence-audits -> EvidenceAudit[] (saved records include `current:boolean`, recomputed against current claim/source content). EvidenceAudit {id,project_id,claim_id,claim_text,claim_fingerprint,reviewed_by:'model',status_scope:'per_evidence',model:string|null,created_at,current,assessments:[{evidence_index,status:'supported'|'partial'|'contradicted'|'insufficient',reason,evidence,source_scope,source_title,position_ambiguous:boolean}]}. Repeated occurrences are marked ambiguous even when a span records the first occurrence; older evidence without a span can also be assessed. `current` indicates source identity, not factual correctness. Backup exports include these records.
Memory {id,project_id,kind:'context'|'decision'|'finding'|'question',content,status:'active'|'proposed'|'superseded',source_ids:string[],supersedes_id:string|null,created_at}
POST /projects/{id}/memories {kind,content,source_ids?,supersedes_id?} -> Memory
PATCH /projects/{id}/memories/{mid} {content?,status?} -> Memory (version history preserved)
DELETE /projects/{id}/memories/{mid} -> {ok:true} (only requested memory, soft-delete)

Report {id,project_id,run_id,title,body,version,created_at,metadata:object}
PATCH /projects/{id}/reports/{rid} {body,title?} -> Report (creates new version)
GET /projects/{id}/reports/{rid}/export?format=md|html|docx|pdf -> download

课题对话

- `DELETE /projects/{id}` 永久删除该课题及其对话、资料、索引和其他课题内记录。成功返回 `{"deleted":true}`，课题不存在返回 404。
- `POST /projects/{id}/conversations` 创建空对话，首次检索或问答时自动命名。`GET /projects/{id}/workspace` 返回 `conversations` 列表和带 `conversation_id` 的消息。没有对话标识的旧消息归入“原有对话”。
- `DELETE /projects/{id}/conversations/{cid}` 删除该对话、消息和关联的检索快照，保留课题资料。`cid=legacy` 删除原有对话的旧消息及其引用的快照。成功返回 `{"deleted":true}`，对话不存在或不属于该课题时返回 404。
- `GET /projects/{id}/conversations/{cid}/retrieval` 返回该对话最近一次待回答的检索。无待回答检索时返回 `null`，资料变更或快照过期时只返回问题及 `stale: true`。备份保留对话和消息，不导出临时检索快照。
- 检索快照绑定所属课题和对话。回答时最多取同一对话最近 8 条消息作为上下文，引用仍须来自本次检索的原文。

POST /projects/{id}/chat {message,conversation_id?} -> {answer,citations:[{document_id,chunk_id,quote,locator}],verification:{status,reason}}; stores user/assistant messages. No configured LLM -> 503. For ordinary text-only chat, citations are checked against source text and the complete answer is assessed by a second model call. With DeepSeek's official API configured and a project PDF original present, chat instead reuses unified retrieval, sends at most four internally rendered page images and their context to `deepseek-flash`, and returns additional `visual_references` and `answer_trace`. Each visual reference contains a source ID, document/page, original PDF hash and rendered-image hash; it is page provenance, not a verified text quotation. Text references require a matching source quote. A second model call reviews each claim; only model-supported claims are displayed, with `partial` if other claims were removed. An incomplete or duplicate review fails closed. The model assessment requires human review and may be wrong. Existing historical messages can omit verification and visual fields. Calls may be retried and incur charges.
Message {id,project_id,role,content,citations,verification?:{status:'supported'|'partial'|'contradicted'|'insufficient',reason},created_at}
POST /projects/{id}/compare {document_ids:string[2..5],fields?:string[1..6],question?:string} -> Comparison (201). Fields: research_question, method, datasets, experimental_setup, metrics, limitations. Each document/field cell reports status, conditions, reason and document-scoped citations. Missing means not found in supplied excerpts, not absent from the whole paper. Model-generated comparisons require human review and are not automated judgments of scientific truth. A comparison permits at most two model calls including retry.
GET /projects/{id}/comparisons -> Comparison[]
GET /projects/{id}/comparisons/{cid} -> Comparison
Experiment {id,project_id,title,hypothesis,config:object,metrics:object,notes,created_at}
POST /projects/{id}/experiments {title,hypothesis?,config?,metrics?,notes?} -> Experiment
GET /projects/{id}/audit -> {events:[{id,action,entity_id,before,after,created_at}]}
GET /projects/{id}/export -> 课题 JSON 备份。包含旧版留存的 `runs` 和 `schedules` 记录。

Multimodal page retrieval: 上传带文字层的 PDF 时保存原件和页面文字。已保存的旧版扫描 PDF 仍可参与视觉检索。 `GET /projects/{id}/multimodal/status` reports PDF page counts and index readiness. `POST /projects/{id}/multimodal/index/{document_id}` builds or resumes SigLIP page vectors; `POST /projects/{id}/multimodal/colsmol/index/{document_id}` builds or resumes ColSmol multi-vectors. `POST /projects/{id}/multimodal/retrieve` accepts `{query?:string,image_base64?:string,mode:'lexical'|'visual'|'hybrid'|'colsmol',limit?:number,document_ids?:string[]}` and returns page results with source, page number, ranks and trace. ColSmol requires a text query; an image query uses SigLIP. Missing models or indexes fail explicitly. `GET /projects/{id}/documents/{document_id}/pages/{page}/image` renders an authenticated original page; optional `pdf_sha256` and `image_sha256` query parameters pin a saved visual reference (409 on mismatch, 422 on invalid format). `GET /projects/{id}/documents/{document_id}/original` downloads the original PDF. The JSON backup contains base64 PDF originals up to 100 MiB aggregate; derived visual indexes are not included and can be rebuilt. Visual retrieval locates pages but does not itself verify their content.

统一检索 `POST /projects/{id}/retrieve/unified` 接受 `{query?:string,image_base64?:string,limit?:number,conversation_id?:string}`. When the optional Qwen3-VL reranker is configured locally or over an authenticated SSH tunnel, it scores the fused candidate window before applying the requested result limit. PDF pages are rendered from project-scoped stored originals, while non-page candidates are scored as text. A remote service receives the question and candidate page images and text. Reranked results include `retrieval_rank`, `retrieval_score` and `rerank_score`; these scores are not calibrated probabilities. `trace.multimodal_rerank.status` is `completed`, `not_run`, or `failed`; `trace.multimodal_rerank_remote` records remote configuration. On failure the original ranking is returned with an explicit warning; no image-based answer or citation verification is implied.

统一检索使用提交的问题和图片进行一次检索。启用语义检索时，`trace.text_semantic_configured` 为真。图文候选融合后的重排状态见 `trace.multimodal_rerank`。生成模型在回答阶段调用。

统一检索的 PDF 页候选可带 `text_evidence:[{chunk_id,locator,quote}]`，按文字排名保留同页最多三段不同的命中原文。每页在文字榜只计一次名次，已有 `quote`、`chunk_id` 和 `chunk_locator` 仍指向排名最高的片段。重排和答复均可以读取这些片段。答复的页面来源也可带 `text_evidence`，它与 `text` 中的页级上下文合计最多 3000 个字符。

BM25 和语义召回以已保存的 Chunk（文字片段）为单位，按 Chunk ID 融合排名并取回原文及定位。统一检索直接用这份文字排序参加图文融合。文字候选可带 `section_path`，旧版检索快照仍可能带 `matched_sentence` 与 `match_span`。搜索诊断用 `scored_unit:"chunk"` 标识评分单位，`corpus_chunks` 统计筛选后的 Chunk。

### Reuse the inspected retrieval batch

`POST /projects/{id}/retrieve/unified` additionally returns `snapshot_id` (32 hexadecimal characters). The server stores the exact question, final returned candidates and retrieval trace. It binds a revision of the project's documents, chunks, PDF originals and page text. The result list is the answer's candidate boundary; the client cannot submit replacement evidence. Snapshots expire after seven days. A source change during retrieval returns HTTP 409 instead of freezing inconsistent results.

`POST /projects/{id}/answer-from-retrieval {snapshot_id:string}` 复用该批次的候选证据。 The question comes from the snapshot. The response is `{snapshot_id,answer,citations,visual_references,verification,answer_trace,used_sources}`. `answer_trace.retrieval_reused=true`, `answer_trace.snapshot_id` and `answer_trace.retrieval` record provenance. `used_sources` is the actual generation context: `{source_id,kind,document_id,title,locator,text,chunk_id?,page_number?,source_scope,pdf_sha256?,image_sha256?}`. No image bytes or local paths are returned or persisted. The existing source packer supplies at most eight sources, at most four PDF images, and at most 3000 characters per source. For a text-only answer provider, PDF candidates contribute their extracted text; `kind=page_text` explicitly identifies this case. Remaining candidates are not silently replaced by new retrieval results.

配好 RESEARCH_LOCAL_ANSWER_BASE_URL 和 RESEARCH_LOCAL_ANSWER_MODEL_NAME 后，循证问答的生成和逐项复核使用该回环服务，包含标有实际页码的 PDF 原页图。两个设置须同时填写。地址格式为 http://127.0.0.1:端口/v1 或 IPv6 回环地址。/api/settings 的 answer_model_configured 指示回答可用，local_answer_model_name 标明已配置的本地模型。model_configured 指主模型的配置状态。回答服务报错时可复用原检索批次重试。

部署清单可指定 `RESEARCH_LOCAL_ANSWER_PROFILE=compact`。模型收到证据编号、标题、实际页码、原文片段和原页图。引用由服务端使用检索快照中的完整来源校验，响应中的原页版本与快照一致。

The answer and a separate claim-level review use the same evidence set. Only validated source references and model-supported claims are displayed; model review still requires human verification. Both messages persist `snapshot_id`; the assistant message additionally stores `used_sources`, citations, verification and answer trace. This does not create a claim in the historical evidence-review collection.

Repeat requests return the already committed response without new model calls or duplicate messages, including after a service restart. A SQLite lease prevents concurrent duplicates across application workers. The request has a 25 minute total deadline and a 30 minute lease, covering the maximum four 300-second provider attempts; a crash may leave the lease busy until expiry. Transport/provider retries inside a single request can still incur provider charges. Failure or cancellation releases the lease; no partial answer messages are committed. A source revision is checked before generation and again within the final commit transaction.

Errors: HTTP 404 for an unknown or other-project snapshot; 409 for changed sources or expired results (re-retrieve); 423 when that batch is already answering (retain results and retry later); 422 for empty evidence, an image-only query without a text question, malformed IDs or extra client-supplied fields; 503 for missing/failed/timed-out model service (retain results and retry). Temporary snapshot/lease records are not part of `/workspace` or project exports; exported historical messages retain their actual evidence and attribution, not a live reusable snapshot.

`GET /projects/{id}/export?include_pdf=false` exports the other project records without PDF binary data and marks `pdf_originals_included:false`; original PDFs remain individually downloadable. The default backup includes PDF bytes and reports `pdf_originals_included:true`.

Memory optionally adds conflicts:[{memory_id,reason}]. Report.metadata.review_state is model_assisted/evidence_changed/edited_requires_review. Manual edits create a new report version, not overwrite history.

Backend documents service interface: `ParsedDocument` dataclass {title,content,kind,metadata}; `parse_document(filename:str, data:bytes)->ParsedDocument`; `chunk_text(text:str, chunk_size:int=900, overlap:int=120)->list[dict]` each {text,locator}; `async fetch_document(url:str)->ParsedDocument`; `async search_papers(query:str,limit:int=8,api_key:str='')->list[dict]` {title,url,authors,year,abstract,doi}. Network fail raises readable service error. Limit input bytes and remote fetch; block internal/private addresses and redirects. Keep imported snippets marked abstract.

Retrieval service interface: `rank_chunks(query:str,chunks:list[dict],limit:int=8,ranker_path:str|None=None)->list[dict]`; chunks {id,document_id,title,text,locator}, output adds score; deterministic CPU baseline incl CJK support. Training module CLI outputs safe JSON weights (no pickle). Training/eval split grouped by query, no test leakage; trained ranker optional.
