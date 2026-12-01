import { useEffect, useRef, useState } from 'react';
import { ApiError, api } from './api';
import { Badge, Button } from './components';
import {
  ArrowUp,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronDown,
  Copy,
  FileText,
  History,
  ImagePlus,
  LoaderCircle,
  MoreHorizontal,
  Plus,
  Search,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import { CitedAnswer } from './CitedAnswer';
import type { ViewProps } from './context';
import { imageBase64, PagePreview } from './MultimodalView';
import type { PageTextEvidence, RetrievalAnswer } from './types';
import './SearchAnswer.css';

interface CommonResult {
  id: string;
  document_id: string;
  title: string;
  text: string;
  locator: string;
  quote: string | null;
  chunk_locator: string | null;
  section_path?: string[];
  matched_sentence?: string;
  ranks: Record<string, number>;
  retrieval_rank?: number;
  rerank_score?: number;
  round_hits?: { round: number; rank: number }[];
}
type Result =
  | (CommonResult & { kind: 'page'; page_number: number; text_evidence?: PageTextEvidence[] })
  | (CommonResult & { kind: 'chunk' });
interface MultiRoundTrace {
  status: 'completed' | 'incomplete' | 'not_run';
  stop_reason: string;
  error_code?: string | null;
  model_attempts: number;
  model_tokens: number | null;
  rejected_queries?: { round: number; query: string; aspect_id: string; reason: string }[];
  aspects: {
    aspect_id: string;
    description: string;
    status: 'open' | 'model_judged_covered';
    review_feedback?: string;
    evidence: { source_id: string; title: string; locator: string; quote: string }[];
  }[];
  rounds: {
    round: number;
    query: string;
    gap: string | null;
    candidates: number;
    new_top20: number | null;
  }[];
}
interface SearchResponse {
  snapshot_id?: string;
  results: Result[];
  trace: {
    warnings: string[];
    indexed_now: { visual: number; image: number };
    multi_round?: MultiRoundTrace;
    text_rerank?: {
      status: 'completed' | 'failed' | 'unverified' | 'not_run';
      reason: string | null;
      remote: boolean;
      rounds: { status: string; candidates: number; model: string | null }[];
    };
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

const stopLabels: Record<string, string> = {
  model_judged_covered: '模型判断与复核均认为要点已有文字依据，仍需人工核对。',
  round_limit: '已达到本次补检轮次上限，未确认全部要点均有依据。',
  no_query: '没有可用的新查询，未确认全部要点均有依据。',
  invalid_gap: '补检查询没有对应未解决的要点，已停止。',
  duplicate_query: '补检查询与已执行查询重复或过于接近，已停止。',
  invalid_anchor: '补检查询的来源锚点无法在原文或原问题中定位，已停止。',
  anchor_missing_in_query: '补检查询没有保留来源锚点，已停止。',
  no_new_top_candidates: '补检前 20 个候选没有此前未见的结果，已停止。',
  model_error: '模型分析未完成，已保留成功的检索结果。',
  review_error: '模型证据复核未完成，已保留成功的检索结果。',
  review_rejected: '模型复核认为部分要点仍缺少支持，未确认资料充分。',
  review_incomplete: '模型复核未能确认要点覆盖原问题，未确认资料充分。',
  followup_failed: '补检未完成，已保留成功的检索结果。',
  model_unavailable: '没有配置主模型，本次只进行了首轮检索。',
  image_only: '仅图片输入时进行图片检索，未进行文字补检。',
  empty_corpus: '当前课题没有可检索的资料。',
};
const errorLabels: Record<string, string> = {
  budget_exhausted: '模型请求或时间达到本次上限',
  timeout: '模型请求超时',
  output_truncated: '模型输出被截断',
  invalid_structure: '模型输出未通过结构校验',
  provider_error: '模型接口返回错误',
  network_error: '模型网络连接失败',
  model_failure: '模型调用未完成',
};

export function UnifiedSearchView({
  workspace,
  perform,
  openDocument,
  query,
  onQueryChange,
  onChat,
  onAdvanced,
  onAnswerSaved,
  modelConfigured = false,
}: Pick<ViewProps, 'workspace' | 'perform' | 'openDocument'> & {
  query: string;
  onQueryChange: (value: string) => void;
  onChat: () => void;
  onAdvanced: () => void;
  onAnswerSaved?: () => Promise<void>;
  modelConfigured?: boolean;
}) {
  const [image, setImage] = useState<File | null>(null);
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [working, setWorking] = useState(false);
  const [answering, setAnswering] = useState(false);
  const [answer, setAnswer] = useState<RetrievalAnswer | null>(null);
  const [answerError, setAnswerError] = useState('');
  const [historyWarning, setHistoryWarning] = useState('');
  const [elapsed, setElapsed] = useState(0);
  const [copyStatus, setCopyStatus] = useState('');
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
    requestVersion.current += 1;
    setResponse(null);
    setAnswer(null);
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
  const hasConversation = working || Boolean(response);
  const firstPaper = workspace.documents[0];
  const suggestions = [
    {
      icon: BookOpen,
      title: '读懂一篇论文',
      description: '研究问题、方法与主要结论',
      query: firstPaper
        ? `《${firstPaper.title}》研究了什么问题，提出了什么方法？`
        : '这篇论文研究了什么问题，提出了什么方法？',
    },
    {
      icon: Search,
      title: '找到实验依据',
      description: '具体实验与结果在哪里',
      query: firstPaper
        ? `《${firstPaper.title}》的主要结论由哪些实验支持？`
        : '论文的主要结论由哪些实验支持？',
    },
    {
      icon: SlidersHorizontal,
      title: '看清研究局限',
      description: '适用条件与尚未解决的问题',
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
          const value = await api<SearchResponse>(`/projects/${context.projectId}/retrieve/unified`, {
            method: 'POST',
            body: {
              query: context.query.trim(),
              limit: 8,
              ...(context.image ? { image_base64: await imageBase64(context.image) } : {}),
            },
          });
          if (isCurrent(version, context)) setResponse(value);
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

  async function answerFromResults() {
    if (
      workingRef.current ||
      answeringRef.current ||
      answer ||
      !modelConfigured ||
      !query.trim() ||
      !response?.snapshot_id ||
      !response.results.length
    )
      return;
    const version = ++requestVersion.current;
    const context = current.current;
    const snapshotId = response.snapshot_id;
    answeringRef.current = true;
    setAnswering(true);
    setAnswerError('');
    try {
      await perform('answer-from-retrieval', async () => {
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
          throw error;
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
      });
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
        <span className="qa-scope">
          <BookOpen size={15} /> 当前资料库 <span>{workspace.documents.length}</span>
        </span>
        <div className="qa-toolbar-actions">
          {hasConversation && (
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
              <button type="button" disabled={busy} onClick={onAdvanced}>
                <SlidersHorizontal size={15} />
                打开高级检索诊断
              </button>
              <details className="qa-runtime-notes">
                <summary>运行说明</summary>
                <p>首次检索新上传的 PDF 时会自动准备页面，可能需要几分钟。</p>
                <p>
                  {modelConfigured
                    ? '检索会将问题和少量候选原文发送给已配置的主模型，最多补检 2 次、请求模型 6 次。回答和引用核查也会调用模型，可能产生 API 用量。'
                    : '未配置主模型时仍可检索，暂不执行模型辅助补检与回答。'}
                </p>
                <p>已配置远程重排时，候选文字和页面图片会发送至重排服务。</p>
              </details>
            </div>
          </details>
        </div>
      </div>

      {!hasConversation && (
        <div className="qa-welcome">
          <div className="qa-welcome-mark" aria-hidden="true">
            <BookOpen size={29} strokeWidth={1.5} />
          </div>
          <h1>从论文里，找到有依据的答案。</h1>
          <p>向你的资料提问，让每个结论都有出处。</p>
        </div>
      )}

      {hasConversation && (
        <div className="qa-conversation" ref={resultsRef}>
          <div className="qa-question" aria-label="本次问题">
            <p>{query.trim() || '查找与这张图片相关的资料'}</p>
            {image && (
              <span>
                <ImagePlus size={14} />
                {image.name}
              </span>
            )}
          </div>
          {working && (
            <div className="qa-progress" role="status">
              <LoaderCircle size={20} className="spin" />
              <div>
                <strong>
                  正在查找相关资料<span className="qa-time">{elapsed} 秒</span>
                </strong>
                <p>正在检索并整理候选证据，完成后会显示来源。首次处理可能较久。</p>
              </div>
            </div>
          )}
          {response && (
            <>
              <div className="qa-results-header">
                <h2>
                  <Check size={17} />
                  检索结果 · {response.results.length} 条
                </h2>
                <span>{documents.length} 篇资料</span>
              </div>
              {response.results.length > 0 ? (
                <>
                  <div className="qa-source-cards" aria-label="检索来源">
                    {documents.slice(0, 3).map((doc) => (
                      <button
                        type="button"
                        key={doc.document_id}
                        onClick={() =>
                          openDocument(
                            doc.document_id,
                            doc.quote || undefined,
                            doc.chunk_locator || doc.locator,
                          )
                        }
                      >
                        <div>
                          <FileText size={15} />
                          <span>
                            {response.results.filter((item) => item.document_id === doc.document_id).length}{' '}
                            条证据
                          </span>
                          <ArrowUpRight size={14} />
                        </div>
                        <strong>{doc.title}</strong>
                        <small>{doc.locator}</small>
                      </button>
                    ))}
                  </div>
                  <details className="qa-evidence-list">
                    <summary>
                      查看 {response.results.length} 条证据
                      <ChevronDown size={15} />
                    </summary>
                    <div className="qa-evidence-items">
                      {response.results.map((result, index) => (
                        <article className="qa-evidence-item" key={result.id}>
                          <div className="qa-evidence-meta">
                            <span>{String(index + 1).padStart(2, '0')}</span>
                            <small>{result.locator}</small>
                          </div>
                          <h3>{result.title}</h3>
                          {!!result.section_path?.length && (
                            <p className="qa-detail-note">{result.section_path.join(' › ')}</p>
                          )}
                          {(result.matched_sentence || result.text) && (
                            <p className="qa-excerpt">{result.matched_sentence || result.text}</p>
                          )}
                          {result.kind === 'page' &&
                            result.text_evidence &&
                            result.text_evidence.length > 1 && (
                              <details>
                                <summary>查看 {result.text_evidence.length} 段命中文字</summary>
                                {result.text_evidence.map((excerpt) => (
                                  <div key={excerpt.chunk_id}>
                                    {!!excerpt.section_path?.length && (
                                      <p className="qa-detail-note">{excerpt.section_path.join(' › ')}</p>
                                    )}
                                    <p className="qa-excerpt">{excerpt.quote}</p>
                                    <button
                                      type="button"
                                      className="qa-text-link"
                                      onClick={() =>
                                        openDocument(result.document_id, excerpt.quote, excerpt.locator)
                                      }
                                    >
                                      查看原文 · {excerpt.locator}
                                      <ArrowUpRight size={13} />
                                    </button>
                                  </div>
                                ))}
                              </details>
                            )}
                          <div className="qa-evidence-actions">
                            {result.quote &&
                              (result.kind === 'chunk' || (result.text_evidence?.length ?? 0) <= 1) && (
                                <button
                                  type="button"
                                  className="qa-text-link"
                                  onClick={() =>
                                    openDocument(
                                      result.document_id,
                                      result.quote || undefined,
                                      result.chunk_locator || result.locator,
                                    )
                                  }
                                >
                                  查看文字原文
                                  <ArrowUpRight size={13} />
                                </button>
                              )}
                            <details>
                              <summary>查看命中来源</summary>
                              {result.retrieval_rank != null && (
                                <p>
                                  重排前融合排名：第 {result.retrieval_rank} 名
                                  {result.rerank_score != null &&
                                    `；重排分数：${result.rerank_score.toFixed(3)}`}
                                  。分数仅用于排序。
                                </p>
                              )}
                              <p>
                                {Object.entries(result.ranks)
                                  .map(
                                    ([channel, rank]) =>
                                      `${({ text: '文字检索', visual: '论文图文检索', image: '图片相似检索' } as Record<string, string>)[channel] || channel}：第 ${rank} 名`,
                                  )
                                  .join('；')}
                              </p>
                              {result.round_hits && (
                                <p>
                                  {result.round_hits
                                    .map((hit) => `第 ${hit.round} 轮排名 ${hit.rank}`)
                                    .join('；')}
                                </p>
                              )}
                            </details>
                          </div>
                          {result.kind === 'page' && (
                            <details className="qa-page-preview">
                              <summary>查看论文原页</summary>
                              <PagePreview projectId={workspace.project.id} result={result} />
                            </details>
                          )}
                        </article>
                      ))}
                    </div>
                  </details>
                  {!answer && (
                    <div className="qa-answer-action">
                      <Button
                        onClick={() => void answerFromResults()}
                        loading={answering}
                        disabled={busy || !modelConfigured || !response.snapshot_id || !query.trim()}
                      >
                        {!answering && <ArrowUpRight size={17} />}根据这些结果回答
                      </Button>
                      <p>
                        {!modelConfigured
                          ? '主模型尚未配置，可以先查看检索证据。'
                          : !query.trim()
                            ? '请补充文字问题后重新检索。'
                            : !response.snapshot_id
                              ? '这批结果无法复用，请重新检索。'
                              : '使用这批证据生成回答，不会再次检索。'}
                      </p>
                    </div>
                  )}
                </>
              ) : (
                <div className="qa-no-results">
                  <Search size={23} />
                  <h3>暂时没有找到相关资料</h3>
                  <p>试试更具体的关键词，或在资料库中补充相关论文。</p>
                </div>
              )}
              {answering && (
                <div className="qa-progress" role="status">
                  <LoaderCircle size={20} className="spin" />
                  <div>
                    <strong>
                      正在阅读证据并核对引用<span className="qa-time">{elapsed} 秒</span>
                    </strong>
                    <p>沿用刚才检索到的资料，正在生成回答。</p>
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
                    <span>
                      <Check size={14} />
                      基于本批检索结果
                    </span>
                  </div>
                  <CitedAnswer
                    answer={answer.answer}
                    citations={answer.citations}
                    onCitation={openCitation}
                  />
                  {answer.verification && (
                    <div className="qa-verification" aria-label="回答证据核查">
                      <Badge
                        tone={
                          answer.verification.status === 'supported'
                            ? 'green'
                            : answer.verification.status === 'contradicted'
                              ? 'red'
                              : 'amber'
                        }
                      >
                        {
                          {
                            supported: '有证据支持',
                            partial: '部分支持',
                            contradicted: '与证据冲突',
                            insufficient: '证据不足',
                            unreviewed: '未核查',
                          }[answer.verification.status]
                        }
                      </Badge>
                      <span>{answer.verification.reason}</span>
                    </div>
                  )}
                  <div className="qa-citations" aria-label="回答依据">
                    {answer.citations.map((citation, index) => (
                      <button
                        type="button"
                        key={`${citation.document_id}-${index}`}
                        onClick={() => openCitation(citation)}
                      >
                        <span>{citation.source_id || index + 1}</span>
                        <div>
                          <strong>
                            {workspace.documents.find((doc) => doc.id === citation.document_id)?.title ||
                              '来源资料'}
                          </strong>
                          <small>{citation.locator}</small>
                        </div>
                        <ArrowUpRight size={14} />
                      </button>
                    ))}
                  </div>
                  {answer.visual_references?.map((ref) => (
                    <details className="answer-page-evidence" key={ref.source_id}>
                      <summary>
                        视觉依据 [{ref.source_id}] · {ref.title} · 第 {ref.page_number} 页
                      </summary>
                      <PagePreview
                        projectId={workspace.project.id}
                        result={ref}
                        expectedPdfSha256={ref.pdf_sha256}
                        expectedImageSha256={ref.image_sha256}
                      />
                    </details>
                  ))}
                  <div className="qa-answer-footer">
                    <button type="button" className="qa-quiet-button" onClick={() => void copyAnswer()}>
                      <Copy size={15} />
                      复制回答
                    </button>
                    <span role="status">{copyStatus}</span>
                    <span className="qa-human-note">模型核查，重要结论请核对原文</span>
                  </div>
                  {historyWarning && (
                    <p className="notice" role="status">
                      {historyWarning}
                    </p>
                  )}
                  <details className="answer-used-sources">
                    <summary>
                      实际用于回答的证据 · {answer.used_sources.length} 条<ChevronDown size={14} />
                    </summary>
                    <p className="qa-detail-note">以下是提供给模型的证据，引用只列出答案实际使用的部分。</p>
                    {answer.used_sources.map((source) => (
                      <div className="answer-source" key={source.source_id}>
                        <strong>
                          [{source.source_id}] {source.title}
                        </strong>
                        <p className="qa-detail-note">
                          {source.locator}
                          {source.section_path?.length ? ` · ${source.section_path.join(' › ')}` : ''}
                          {source.kind === 'page_image' ? ' · 同时提供原页图片' : ''}
                        </p>
                        {source.text_evidence?.map((excerpt) => (
                          <div key={excerpt.chunk_id}>
                            {!!excerpt.section_path?.length && (
                              <p className="qa-detail-note">{excerpt.section_path.join(' › ')}</p>
                            )}
                            <button
                              type="button"
                              className="qa-text-link"
                              onClick={() => openDocument(source.document_id, excerpt.quote, excerpt.locator)}
                            >
                              文字原文 · {excerpt.locator}
                              <ArrowUpRight size={13} />
                            </button>
                            <p className="source-text">{excerpt.quote}</p>
                          </div>
                        ))}
                        {(source.text || !source.text_evidence?.length) &&
                          !source.text_evidence?.some((excerpt) => excerpt.quote === source.text) && (
                            <p className="source-text">
                              {source.text || '该页没有可提取文字，模型读取原页图片。'}
                            </p>
                          )}
                        <button
                          type="button"
                          className="qa-text-link"
                          onClick={() =>
                            openDocument(source.document_id, source.text || undefined, source.locator)
                          }
                        >
                          核对来源
                          <ArrowUpRight size={13} />
                        </button>
                      </div>
                    ))}
                  </details>
                </section>
              )}
              <details className="qa-trace">
                <summary>
                  <SlidersHorizontal size={14} />
                  检索详情
                  {(response.trace.warnings.length > 0 ||
                    response.trace.text_rerank?.status === 'failed' ||
                    response.trace.text_rerank?.status === 'unverified') && (
                    <span className="qa-warning-dot">部分步骤未完成</span>
                  )}
                  <ChevronDown size={14} />
                </summary>
                <div className="qa-trace-content">
                  {response.trace.warnings.map((warning) => (
                    <p className="notice" key={warning}>
                      {warning}
                    </p>
                  ))}
                  {response.trace.text_rerank?.status === 'completed' && (
                    <p className="small muted">
                      文字候选已完成 CrossEncoder 重排
                      {response.trace.text_rerank.remote ? '（远程服务）' : ''}，共执行{' '}
                      {
                        response.trace.text_rerank.rounds.filter((round) => round.status === 'completed')
                          .length
                      }{' '}
                      轮。
                      {response.trace.text_rerank.rounds.find((round) => round.model)?.model &&
                        ` 使用模型：${response.trace.text_rerank.rounds.find((round) => round.model)?.model}。`}
                    </p>
                  )}
                  {response.trace.text_rerank?.reason === 'not_configured' && (
                    <p className="small muted">本次未配置文字 CrossEncoder 重排。</p>
                  )}
                  {(response.trace.text_rerank?.status === 'failed' ||
                    response.trace.text_rerank?.status === 'unverified') && (
                    <p className="notice">文字重排未在所有检索轮次完成，请检查重排服务或补检提示。</p>
                  )}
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
                    <p className="small muted">本次未启用多模态重排，结果按检索融合排序。</p>
                  )}
                  {response.trace.multi_round && (
                    <details className="multiround-trace">
                      <summary>查看检索过程 · {response.trace.multi_round.rounds.length} 轮</summary>
                      <p className="small muted">
                        {stopLabels[response.trace.multi_round.stop_reason] || '本次检索已结束。'}
                      </p>
                      {response.trace.multi_round.error_code && (
                        <p className="small muted">
                          原因：{errorLabels[response.trace.multi_round.error_code] || '未能确定'}
                        </p>
                      )}
                      <ol>
                        {response.trace.multi_round.rounds.map((round) => (
                          <li key={round.round}>
                            <strong>第 {round.round} 轮</strong>：{round.query || '图片查询'}
                            {round.gap && <span>（补充查找：{round.gap}）</span>}
                            {round.new_top20 != null && (
                              <span> · 前 20 个中新增 {round.new_top20} 条候选</span>
                            )}
                          </li>
                        ))}
                      </ol>
                      {Boolean(response.trace.multi_round.rejected_queries?.length) && (
                        <details>
                          <summary>未执行的备选查询</summary>
                          <ul>
                            {response.trace.multi_round.rejected_queries?.map((item, index) => (
                              <li key={`${item.round}-${index}`}>
                                {item.query}：{stopLabels[item.reason] || '未通过查询校验。'}
                              </li>
                            ))}
                          </ul>
                        </details>
                      )}
                      {response.trace.multi_round.aspects.length > 0 && (
                        <div>
                          <strong>待核查要点</strong>
                          <ul>
                            {response.trace.multi_round.aspects.map((aspect) => (
                              <li key={aspect.aspect_id}>
                                {aspect.description}：
                                {aspect.status === 'open' ? '尚待核对' : '模型初判已有原文依据'}
                                {aspect.review_feedback && (
                                  <p className="small muted">模型复核：{aspect.review_feedback}</p>
                                )}
                                {aspect.evidence.map((evidence, index) => (
                                  <p className="small muted" key={`${evidence.source_id}-${index}`}>
                                    {evidence.title} · {evidence.locator}：{evidence.quote}
                                  </p>
                                ))}
                              </li>
                            ))}
                          </ul>
                          <p className="small muted">原文可以定位，不代表它一定支持模型判断。</p>
                        </div>
                      )}
                      <p className="small muted">
                        模型请求 {response.trace.multi_round.model_attempts} 次
                        {response.trace.multi_round.model_tokens != null &&
                          ` · 服务报告 ${response.trace.multi_round.model_tokens} tokens`}
                      </p>
                    </details>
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
            placeholder={hasConversation ? '修改问题或提出一个新问题…' : '问问你的论文，或上传一张图表…'}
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
            <span className="qa-composer-scope">
              <BookOpen size={14} />
              当前课题
            </span>
            <button
              className="qa-submit"
              type="submit"
              aria-label="检索资料"
              title="检索资料 · Enter"
              disabled={busy || (!query.trim() && !image)}
            >
              {working ? <LoaderCircle size={19} className="spin" /> : <ArrowUp size={20} />}
              <span>检索</span>
            </button>
          </div>
        </form>
        <div className="qa-compose-hint">
          <span>{hasConversation ? '修改问题后，需要重新检索。' : '先检索资料，再根据同一批证据回答。'}</span>
          <span>Enter 发送 · Shift + Enter 换行</span>
        </div>
      </div>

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
              <strong>{item.title}</strong>
              <span>{item.description}</span>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
