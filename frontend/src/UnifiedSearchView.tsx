import { useEffect, useRef, useState } from 'react';
import { ApiError, api } from './api';
import { Button } from './components';
import {
  ArrowUp,
  ArrowUpRight,
  BookOpen,
  ChevronDown,
  Copy,
  FileText,
  History,
  ImagePlus,
  LoaderCircle,
  MessageSquare,
  MoreHorizontal,
  Plus,
  Search,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { CitedAnswer } from './CitedAnswer';
import type { ConversationContext, ViewProps } from './context';
import { imageBase64 } from './MultimodalView';
import { OriginalPageDialog, RetrievalEvidence } from './RetrievalEvidence';
import type { PreviewPage, Result } from './RetrievalEvidence';
import type { Conversation, RetrievalAnswer } from './types';
import './SearchAnswer.css';

export interface SearchResponse {
  conversation?: Conversation;
  snapshot_id?: string;
  results: Result[];
  trace: {
    warnings: string[];
    text_semantic_configured?: boolean;
    visual_used?: boolean;
    image_used?: boolean;
    indexed_now: { visual: number; image: number };
    multimodal_rerank_remote?: boolean;
    multimodal_rerank?: {
      status: 'completed' | 'failed' | 'not_run';
      model?: string;
      candidates: number;
      page_candidates?: number;
      reason?: string;
    };
  };
}

export function UnifiedSearchView({
  conversation,
  restored,
  workspace,
  perform,
  openDocument,
  query,
  onQueryChange,
  onChat,
  onAdvanced,
  onAnswerSaved,
  onSettings,
  modelConfigured = false,
}: Pick<ViewProps, 'workspace' | 'perform' | 'openDocument'> & {
  conversation?: ConversationContext;
  restored?: SearchResponse | null;
  query: string;
  onQueryChange: (value: string) => void;
  onChat: () => void;
  onAdvanced: () => void;
  onAnswerSaved?: () => Promise<void>;
  onSettings?: () => void;
  modelConfigured?: boolean;
}) {
  const [image, setImage] = useState<File | null>(null);
  const [response, setResponse] = useState<SearchResponse | null>(restored ?? null);
  const previousInput = useRef({ projectId: workspace.project.id, query, image });
  const [working, setWorking] = useState(false);
  const [answering, setAnswering] = useState(false);
  const [answer, setAnswer] = useState<RetrievalAnswer | null>(null);
  const [answerError, setAnswerError] = useState('');
  const [historyWarning, setHistoryWarning] = useState('');
  const [elapsed, setElapsed] = useState(0);
  const [copyStatus, setCopyStatus] = useState('');
  const [previewPage, setPreviewPage] = useState<PreviewPage | null>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const resultsRef = useRef<HTMLDivElement>(null);
  const answerRef = useRef<HTMLElement>(null);
  const workingRef = useRef(false);
  const answeringRef = useRef(false);
  const requestVersion = useRef(0);
  const current = useRef({ projectId: workspace.project.id, query, image });
  current.current = { projectId: workspace.project.id, query, image };
  const mounted = useRef(true);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      requestVersion.current += 1;
    };
  }, []);

  useEffect(() => {
    const previous = previousInput.current;
    if (previous.projectId === workspace.project.id && previous.query === query && previous.image === image)
      return;
    previousInput.current = current.current;
    requestVersion.current += 1;
    setResponse(null);
    setAnswer(null);
    setPreviewPage(null);
    setAnswerError('');
    setHistoryWarning('');
    setWorking(false);
    setAnswering(false);
    workingRef.current = false;
    answeringRef.current = false;
  }, [workspace.project.id, query, image]);

  const busy = working || answering;

  useEffect(() => {
    if (!busy) return;
    const started = Date.now();
    setElapsed(0);
    const timer = window.setInterval(() => setElapsed(Math.floor((Date.now() - started) / 1000)), 1000);
    return () => window.clearInterval(timer);
  }, [working, answering, busy]);

  useEffect(() => {
    if (answer) answerRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
    else if (response) resultsRef.current?.scrollIntoView({ behavior: 'smooth', block: 'start' });
  }, [answer, response]);

  useEffect(() => {
    setCopyStatus('');
  }, [answer]);

  const documents = (response?.results || []).filter(
    (result, index, results) =>
      results.findIndex((item) => item.document_id === result.document_id) === index,
  );
  const previousMessages =
    conversation?.current || conversation?.legacy
      ? workspace.messages.filter((message) => !answer || message.snapshot_id !== answer.snapshot_id)
      : [];
  const hasConversation = working || Boolean(response) || previousMessages.length > 0;
  const firstPaper = workspace.documents[0];
  const suggestions = workspace.project.demo
    ? [
        {
          icon: BookOpen,
          title: '为什么按查询分组？',
          query: '根据示例资料 B，按查询分组是为了防止什么情况？',
        },
        { icon: Search, title: '测试集能否用于调参？', query: '根据示例资料 B，最终测试集不参与什么？' },
      ]
    : [
        ...(firstPaper && workspace.project.question?.trim()
          ? [{ icon: MessageSquare, title: '课题问题', query: workspace.project.question.trim() }]
          : []),
        {
          icon: BookOpen,
          title: '研究方法',
          query: firstPaper
            ? `《${firstPaper.title}》研究了什么问题，提出了什么方法？`
            : '这篇论文研究了什么问题，提出了什么方法？',
        },
        {
          icon: Search,
          title: '实验依据',
          query: firstPaper
            ? `《${firstPaper.title}》的主要结论由哪些实验支持？`
            : '论文的主要结论由哪些实验支持？',
        },
        {
          icon: SlidersHorizontal,
          title: '研究局限',
          query: firstPaper
            ? `《${firstPaper.title}》的方法有哪些局限和适用条件？`
            : '这些论文中的方法有哪些局限和适用条件？',
        },
      ];

  function openCitation(citation: RetrievalAnswer['citations'][number]) {
    openDocument(citation.document_id, citation.quote, citation.locator, citation.chunk_span);
  }

  async function copyAnswer() {
    if (!answer) return;
    try {
      await navigator.clipboard.writeText(answer.answer);
      setCopyStatus('已复制');
    } catch {
      setCopyStatus('复制失败，请选择正文复制');
    }
  }

  function isCurrent(version: number, context: typeof current.current) {
    return (
      mounted.current &&
      version === requestVersion.current &&
      context.projectId === current.current.projectId &&
      context.query === current.current.query &&
      context.image === current.current.image
    );
  }

  async function search() {
    if (workingRef.current || answeringRef.current || (!query.trim() && !image)) return;
    const version = ++requestVersion.current;
    const context = current.current;
    workingRef.current = true;
    setWorking(true);
    setResponse(null);
    setAnswer(null);
    setAnswerError('');
    setHistoryWarning('');
    try {
      await perform('unified-search', async () => {
        try {
          const conversationId = await conversation?.ensureId();
          const value = await api<SearchResponse>(`/projects/${context.projectId}/retrieve/unified`, {
            method: 'POST',
            body: {
              query: context.query.trim(),
              conversation_id: conversationId,
              limit: 8,
              ...(context.image ? { image_base64: await imageBase64(context.image) } : {}),
            },
          });
          if (value.conversation) conversation?.onRetrieved(value.conversation);
          if (!isCurrent(version, context)) return;
          setResponse(value);
          if (modelConfigured && context.query.trim() && value.snapshot_id && value.results.length) {
            setWorking(false);
            await requestAnswer(value.snapshot_id, version, context);
          }
        } catch (error) {
          if (isCurrent(version, context)) throw error;
        }
      });
    } finally {
      if (isCurrent(version, context)) {
        workingRef.current = false;
        setWorking(false);
      }
    }
  }

  async function retryAnswer() {
    if (workingRef.current || answeringRef.current || !response?.snapshot_id || !answerError) return;
    const snapshotId = response.snapshot_id;
    const version = ++requestVersion.current;
    const context = current.current;
    await perform('answer-from-retrieval', () => requestAnswer(snapshotId, version, context));
  }

  async function requestAnswer(snapshotId: string, version: number, context: typeof current.current) {
    answeringRef.current = true;
    setAnswering(true);
    setAnswerError('');
    try {
      let value: RetrievalAnswer;
      try {
        value = await api<RetrievalAnswer>(`/projects/${context.projectId}/answer-from-retrieval`, {
          method: 'POST',
          body: { snapshot_id: snapshotId },
        });
        if (!isCurrent(version, context)) return;
        if (value.snapshot_id !== snapshotId) throw new Error('回答与本次检索不匹配，请重新检索。');
      } catch (error) {
        if (!isCurrent(version, context)) return;
        setAnswerError(error instanceof Error ? error.message : '回答未完成，请重试。');
        if (error instanceof ApiError && [404, 409, 410].includes(error.status)) setResponse(null);
        return;
      }
      setAnswer(value);
      try {
        await onAnswerSaved?.();
      } catch {
        if (isCurrent(version, context))
          setHistoryWarning(
            '回答已生成，但历史记录刷新失败。当前答案和引用仍可查看，稍后可重新打开历史问答。',
          );
      }
    } finally {
      if (isCurrent(version, context)) {
        answeringRef.current = false;
        setAnswering(false);
      }
    }
  }

  return (
    <section
      className={`qa-workspace ${hasConversation ? 'has-conversation' : 'is-empty'}`}
      aria-label="检索问答"
    >
      <div className="qa-toolbar">
        {hasConversation && (
          <h1 className="qa-project-title" title={workspace.project.title}>
            {workspace.project.title}
          </h1>
        )}
        <div className="qa-toolbar-actions">
          {response && (
            <button
              type="button"
              disabled={busy}
              className="qa-quiet-button"
              onClick={() => {
                onQueryChange('');
                setImage(null);
                if (fileRef.current) fileRef.current.value = '';
                inputRef.current?.focus();
              }}
            >
              <Plus size={16} /> 新问题
            </button>
          )}
          <button type="button" className="qa-quiet-button" disabled={busy} onClick={onChat}>
            <History size={16} />
            <span>历史问答</span>
          </button>
          <details className="qa-tools">
            <summary aria-label="更多工具">
              <MoreHorizontal size={19} />
            </summary>
            <div className="qa-tools-menu">
              <button
                type="button"
                disabled={busy}
                onClick={(event) => {
                  event.currentTarget.closest('details')?.removeAttribute('open');
                  onAdvanced();
                }}
              >
                <SlidersHorizontal size={15} />
                打开高级检索诊断
              </button>
              <details className="qa-runtime-notes">
                <summary>运行说明</summary>
                <p>首次检索新上传的 PDF 时会自动准备页面，可能需要几分钟。</p>
                <p>回答与引用核查会调用配置的回答模型，可能产生 API 用量。</p>
                <p>已配置远程重排时，候选文字和页面图片会发送至重排服务。</p>
              </details>
            </div>
          </details>
        </div>
      </div>

      {!hasConversation && (
        <div className="qa-welcome">
          <h1>{workspace.project.title}</h1>
        </div>
      )}

      {previousMessages.length > 0 && (
        <section className="qa-history" aria-label="对话记录">
          {previousMessages.map((message) =>
            message.role === 'user' ? (
              <p className="qa-past-question" key={message.id}>
                {message.content}
              </p>
            ) : (
              <article className="snapshot-answer" key={message.id}>
                <CitedAnswer
                  answer={message.content}
                  citations={message.citations || []}
                  visualReferences={message.visual_references}
                  onCitation={openCitation}
                  onVisualCitation={setPreviewPage}
                />
                {message.citations?.map((citation, index) => (
                  <button key={index} className="qa-text-link" onClick={() => openCitation(citation)}>
                    {citation.source_id && '[' + citation.source_id + '] '}
                    {workspace.documents.find((doc) => doc.id === citation.document_id)?.title || '原文'}
                    {' · '}
                    {citation.locator}
                  </button>
                ))}
                {message.visual_references?.map((ref) => (
                  <button key={ref.source_id} className="qa-text-link" onClick={() => setPreviewPage(ref)}>
                    [{ref.source_id}] {ref.title} · 第 {ref.page_number} 页
                  </button>
                ))}
                {message.verification && (
                  <details className="qa-answer-review">
                    <summary>
                      模型核查 <ChevronDown size={13} />
                    </summary>
                    <p>{message.verification.reason}</p>
                  </details>
                )}
              </article>
            ),
          )}
        </section>
      )}
      {(working || response) && (
        <div className="qa-conversation" ref={resultsRef}>
          <div className="qa-question" aria-label="本次问题">
            <p>{query.trim() || '图片检索'}</p>
            {image && (
              <span>
                <ImagePlus size={14} />
                {image.name}
              </span>
            )}
          </div>
          {(working || answering) && (
            <div className="qa-progress" role="status">
              <LoaderCircle size={20} className="spin" />
              <div>
                <strong>
                  {answering ? '正在生成回答并核对引用' : '正在检索资料并排序'}
                  <span className="qa-time">{elapsed} 秒</span>
                </strong>
              </div>
            </div>
          )}
          {answer && (
            <section className="snapshot-answer" aria-label="本次回答" ref={answerRef}>
              <div className="answer-heading">
                <h2>
                  <BookOpen size={20} />
                  回答
                </h2>
              </div>
              <CitedAnswer
                answer={answer.answer}
                citations={answer.citations}
                visualReferences={answer.visual_references}
                onCitation={openCitation}
                onVisualCitation={setPreviewPage}
              />
              <div className="qa-answer-footer">
                <button type="button" className="qa-quiet-button" onClick={() => void copyAnswer()}>
                  <Copy size={15} />
                  复制回答
                </button>
                {answer.verification && (
                  <details className="qa-answer-review">
                    <summary>
                      模型核查
                      <ChevronDown size={13} />
                    </summary>
                    <p>
                      {
                        {
                          supported: '模型判断有证据支持',
                          partial: '模型判断部分受支持',
                          contradicted: '模型判断与证据冲突',
                          insufficient: '模型判断证据不足',
                          unreviewed: '未核查',
                        }[answer.verification.status]
                      }
                      {answer.verification.reason && `。${answer.verification.reason}`}
                    </p>
                  </details>
                )}
                <span role="status">{copyStatus}</span>
              </div>
              {historyWarning && (
                <p className="notice" role="status">
                  {historyWarning}
                </p>
              )}
            </section>
          )}
          {response && (
            <>
              <div className="qa-results-header">
                <h2>检索结果 · {response.results.length} 条</h2>
              </div>
              {response.results.length > 0 ? (
                <>
                  <div className="qa-source-list" aria-label="检索来源">
                    {documents.slice(0, 3).map((doc) => (
                      <button
                        type="button"
                        key={doc.document_id}
                        onClick={() => {
                          if (doc.kind === 'page') setPreviewPage(doc);
                          else
                            openDocument(
                              doc.document_id,
                              doc.quote || undefined,
                              doc.chunk_locator || doc.locator,
                            );
                        }}
                      >
                        <FileText size={18} aria-hidden="true" />
                        <span className="qa-source-content">
                          <strong>{doc.title}</strong>
                          <span className="qa-source-location">{doc.locator}</span>
                          {(doc.matched_sentence || doc.quote || doc.text) && (
                            <span className="qa-source-excerpt">
                              {doc.matched_sentence || doc.quote || doc.text}
                            </span>
                          )}
                        </span>
                        <ArrowUpRight size={16} aria-hidden="true" />
                      </button>
                    ))}
                  </div>
                  <RetrievalEvidence
                    results={response.results}
                    answer={answer}
                    workspace={workspace}
                    openDocument={openDocument}
                    openPage={setPreviewPage}
                  />
                  {!answer &&
                    !answering &&
                    (answerError || !modelConfigured || !query.trim() || !response.snapshot_id) && (
                      <div className="qa-answer-action">
                        {answerError && (
                          <Button onClick={() => void retryAnswer()} disabled={busy}>
                            重试回答
                          </Button>
                        )}
                        {!modelConfigured ? (
                          <p>
                            尚未配置回答模型。
                            {onSettings && (
                              <button type="button" className="qa-text-link" onClick={onSettings}>
                                打开模型设置
                              </button>
                            )}
                          </p>
                        ) : !query.trim() ? (
                          <p>请补充文字问题后重新检索。</p>
                        ) : !response.snapshot_id ? (
                          <p>这批结果无法复用，请重新检索。</p>
                        ) : null}
                      </div>
                    )}
                </>
              ) : (
                <div className="qa-no-results">
                  <Search size={23} />
                  <h3>未找到相关资料</h3>
                </div>
              )}
              <details className="qa-trace">
                <summary>
                  <SlidersHorizontal size={14} />
                  检索详情
                  {response.trace.multimodal_rerank?.status === 'failed' && (
                    <span className="qa-warning-dot">部分步骤未完成</span>
                  )}
                  <ChevronDown size={14} />
                </summary>
                <div className="qa-trace-content">
                  {response.trace.text_semantic_configured &&
                    response.results.some((result) => result.ranks.text != null) && (
                      <p className="small muted">文字检索 · 关键词与语义混合检索</p>
                    )}
                  {response.trace.visual_used && <p className="small muted">页面检索 · ColSmol</p>}
                  {response.trace.image_used && <p className="small muted">图片检索 · SigLIP2</p>}
                  {response.trace.warnings.map((warning) => (
                    <p className="notice" key={warning}>
                      {warning}
                    </p>
                  ))}
                  {response.trace.multimodal_rerank?.status === 'completed' && (
                    <p className="small muted">
                      已对 {response.trace.multimodal_rerank.candidates} 条候选进行多模态重排
                      {response.trace.multimodal_rerank_remote ? '（远程服务）' : ''}，其中{' '}
                      {response.trace.multimodal_rerank.page_candidates ?? 0} 条包含论文页面图片。
                      {response.trace.multimodal_rerank.model &&
                        ` 使用模型：${response.trace.multimodal_rerank.model}。`}
                    </p>
                  )}
                  {response.trace.multimodal_rerank?.reason === 'not_configured' && (
                    <p className="small muted">排序方式 · 检索结果融合排序</p>
                  )}
                </div>
              </details>
            </>
          )}
        </div>
      )}

      <div className={`qa-compose-area ${hasConversation ? 'at-bottom' : ''}`}>
        {answerError && (
          <p className="notice error" role="alert">
            {answerError}
          </p>
        )}
        <form
          className="qa-composer"
          onSubmit={(event) => {
            event.preventDefault();
            void search();
          }}
        >
          <textarea
            ref={inputRef}
            aria-label="检索问题"
            maxLength={3000}
            disabled={busy}
            rows={hasConversation ? 2 : 3}
            value={query}
            placeholder="输入问题或关键词"
            onChange={(event) => onQueryChange(event.target.value)}
            onKeyDown={(event) => {
              if (
                event.key === 'Enter' &&
                !event.shiftKey &&
                !event.nativeEvent.isComposing &&
                event.keyCode !== 229
              ) {
                event.preventDefault();
                void search();
              }
            }}
          />
          {image && (
            <div className="qa-attachment">
              <ImagePlus size={15} />
              <span>{image.name}</span>
              <button
                type="button"
                aria-label="移除检索图片"
                disabled={busy}
                onClick={() => {
                  setImage(null);
                  if (fileRef.current) fileRef.current.value = '';
                }}
              >
                <X size={14} />
              </button>
            </div>
          )}
          <div className="qa-composer-bottom">
            {import.meta.env.VITE_IMAGE_QUERY === '1' && (
              <label className={`qa-attach-button ${busy ? 'disabled' : ''}`} title="上传图片检索">
                <ImagePlus size={18} />
                <span>添加图片</span>
                <input
                  ref={fileRef}
                  className="qa-sr-only"
                  aria-label="检索图片"
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  disabled={busy}
                  onChange={(event) => setImage(event.target.files?.[0] || null)}
                />
              </label>
            )}
            <button
              className="qa-submit"
              type="submit"
              aria-label="检索资料"
              title={modelConfigured && query.trim() ? '检索并回答 · Enter' : '检索资料 · Enter'}
              disabled={busy || (!query.trim() && !image)}
            >
              {busy ? <LoaderCircle size={19} className="spin" /> : <ArrowUp size={20} />}
              <span>{modelConfigured && query.trim() ? '提问' : '检索'}</span>
            </button>
          </div>
        </form>
      </div>

      {previewPage && (
        <OriginalPageDialog
          projectId={workspace.project.id}
          page={previewPage}
          onClose={() => setPreviewPage(null)}
        />
      )}
      {!hasConversation && (
        <div className="qa-suggestions">
          {suggestions.map((item) => (
            <button
              type="button"
              key={item.title}
              disabled={busy}
              onClick={() => {
                onQueryChange(item.query);
                inputRef.current?.focus();
              }}
            >
              <item.icon size={18} />
              {item.title}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
