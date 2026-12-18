import { useEffect, useRef, useState } from 'react';
import {
  ArrowDownToLine,
  ArrowRight,
  BookOpen,
  Code2,
  FileText,
  FileCheck2,
  FlaskConical,
  History,
  Layers3,
  LoaderCircle,
  MessageSquare,
  Pencil,
  Plus,
  Save,
  Search,
  Send,
} from 'lucide-react';
import { api, download, formatDate } from './api';
import { Badge, Button, EmptyState, Field, Markdown, Modal, SectionTitle } from './components';
import type { ConversationContext, ViewProps } from './context';
import type { Experiment, Report, RetrievedChunk, RetrievalTrace } from './types';
import { claimLabels } from './KnowledgeViews';
import { UnifiedSearchView, type SearchResponse } from './UnifiedSearchView';
import { PagePreview } from './MultimodalView';
import {
  RetrievalDiagnosticControls,
  RetrievalRanks,
  RetrievalTraceSummary,
  formatRetrievalScore,
  validateRetrievalOptions,
} from './RetrievalDiagnostics';
import type { DiagnosticSnapshot, RetrievalOptions } from './RetrievalDiagnostics';

type ReportViewProps = ViewProps & {
  requestNavigation: (action: () => void) => void;
  registerUnsavedChanges: (check: () => boolean) => () => void;
};

export function ReportsView(props: ReportViewProps) {
  const { workspace: w } = props;
  const [selected, setSelected] = useState(() => w.reports[w.reports.length - 1]?.id || '');
  const report = w.reports.find((r) => r.id === selected) || w.reports[w.reports.length - 1];
  useEffect(() => {
    if (!selected && report) setSelected(report.id);
  }, [selected, report]);
  return (
    <>
      <SectionTitle
        eyebrow="WRITE WHAT THE EVIDENCE SAYS"
        title="研究报告"
        description="编辑、审阅并导出研究成果。每次保存都会保留新版本。"
      />
      {w.reports.length ? (
        <div className="report-layout">
          <aside className="panel report-list">
            <div className="panel-heading">
              <h2>报告与版本</h2>
              <span className="count-label">{w.reports.length}</span>
            </div>
            {[...w.reports].reverse().map((r) => (
              <button
                key={r.id}
                className={`report-list-item ${r.id === report?.id ? 'selected' : ''}`}
                onClick={() => {
                  if (r.id !== report?.id) props.requestNavigation(() => setSelected(r.id));
                }}
              >
                <FileText size={18} />
                <div>
                  <strong>{r.title}</strong>
                  <small>
                    版本 {r.version} · {formatDate(r.created_at)}
                  </small>
                </div>
              </button>
            ))}
          </aside>
          {report && (
            <ReportEditor
              key={`${report.id}-${report.version}`}
              {...props}
              report={report}
              onSaved={setSelected}
            />
          )}
        </div>
      ) : (
        <div className="panel">
          <EmptyState
            icon={<FileText size={32} />}
            title="暂无历史报告"
            description="已保存的报告可在这里查看和导出。"
          />
        </div>
      )}
    </>
  );
}

function ReportEditor({
  workspace: w,
  report,
  busy,
  perform,
  refresh,
  openDocument,
  registerUnsavedChanges,
  onSaved,
}: ReportViewProps & { report: Report; onSaved: (id: string) => void }) {
  const [title, setTitle] = useState(report.title);
  const [body, setBody] = useState(report.body);
  const [editing, setEditing] = useState(false);
  const [format, setFormat] = useState('md');
  const [isSaving, setIsSaving] = useState(false);
  const savingRef = useRef(false);
  const dirty = title !== report.title || body !== report.body;
  useEffect(() => registerUnsavedChanges(() => dirty), [dirty, registerUnsavedChanges]);
  const bodyTitle = body
    .trimStart()
    .match(/^#\s+([^\n]+)\r?(?:\n|$)/)?.[1]
    .trim();
  const claimIds = Array.isArray(report.metadata?.claim_ids)
    ? report.metadata.claim_ids.filter((id): id is string => typeof id === 'string')
    : [];
  useEffect(() => {
    if (!dirty) return;
    const warn = (event: BeforeUnloadEvent) => {
      event.preventDefault();
    };
    window.addEventListener('beforeunload', warn);
    return () => window.removeEventListener('beforeunload', warn);
  }, [dirty]);

  async function saveReport() {
    if (savingRef.current || !dirty || !body.trim() || !title.trim()) return;
    savingRef.current = true;
    setIsSaving(true);
    try {
      await perform(
        'save-report',
        async () => {
          const saved = await api<Report>(`/projects/${w.project.id}/reports/${report.id}`, {
            method: 'PATCH',
            body: { title: title.trim(), body },
          });
          await refresh();
          onSaved(saved.id);
        },
        '报告新版本已保存',
      );
    } finally {
      savingRef.current = false;
      setIsSaving(false);
    }
  }
  return (
    <section className="panel report-editor">
      <div className="report-toolbar">
        <div className="segmented">
          <button className={!editing ? 'selected' : ''} onClick={() => setEditing(false)}>
            <BookOpen size={14} />
            预览
          </button>
          <button className={editing ? 'selected' : ''} onClick={() => setEditing(true)}>
            <Pencil size={14} />
            编辑
          </button>
        </div>
        <div className="report-tools">
          <select
            aria-label="导出报告格式"
            value={format}
            disabled={isSaving}
            onChange={(e) => setFormat(e.target.value)}
          >
            <option value="md">Markdown</option>
            <option value="html">HTML</option>
            <option value="docx">Word</option>
            <option value="pdf">PDF</option>
          </select>
          <Button
            variant="secondary"
            disabled={isSaving}
            loading={busy === 'export-report'}
            onClick={() => {
              if (savingRef.current) return;
              void perform(
                'export-report',
                () =>
                  download(
                    `/projects/${w.project.id}/reports/${report.id}/export?format=${format}`,
                    `${report.title}.${format}`,
                  ),
                '报告已开始下载',
              );
            }}
          >
            <ArrowDownToLine size={15} />
            导出已保存版本
          </Button>
        </div>
      </div>
      <div className="report-heading">
        <Badge>版本 {report.version}</Badge>
        {['evidence_changed', 'edited_requires_review'].includes(String(report.metadata?.review_state)) && (
          <Badge tone="amber">证据或正文已变更 · 需要复核</Badge>
        )}
        <small>{formatDate(report.created_at, true)}</small>
        {dirty && <Badge tone="amber">有未保存修改</Badge>}
      </div>
      {editing ? (
        <div className="report-edit-fields">
          <Field label="报告标题">
            <input value={title} disabled={isSaving} onChange={(e) => setTitle(e.target.value)} />
          </Field>
          <Field label="正文（Markdown）">
            <textarea
              className="report-body-input"
              value={body}
              disabled={isSaving}
              onChange={(e) => setBody(e.target.value)}
              spellCheck={false}
            />
          </Field>
        </div>
      ) : (
        <article className="report-preview">
          {bodyTitle !== title.trim() && <h1>{title}</h1>}
          <Markdown>{body}</Markdown>
        </article>
      )}
      {!editing && (
        <section className="report-evidence-index" aria-label="报告证据索引">
          <div className="report-evidence-heading">
            <h2>
              <FileCheck2 size={17} />
              证据索引
            </h2>
            <span>当前主张与审阅状态 · 点击查看已保存原文</span>
          </div>
          {claimIds.length ? (
            claimIds.map((id, index) => {
              const claim = w.claims.find((item) => item.id === id);
              return (
                <article className="report-evidence-item" key={id}>
                  <div className="report-evidence-label">
                    <strong>C{index + 1}</strong>
                    {claim && (
                      <Badge
                        tone={
                          claim.status === 'supported'
                            ? 'green'
                            : claim.status === 'contradicted'
                              ? 'red'
                              : 'amber'
                        }
                      >
                        {claimLabels[claim.status]}
                      </Badge>
                    )}
                    <small>
                      {claim?.reviewed_by === 'human'
                        ? '人工审阅'
                        : claim?.reviewed_by === 'model'
                          ? '模型初审'
                          : '尚未审阅'}
                    </small>
                  </div>
                  <p>{claim?.text || '这条主张目前不可用，请核对课题备份与研究记录。'}</p>
                  {claim?.evidence.length ? (
                    claim.evidence.map((evidence, quoteIndex) => {
                      const source = w.documents.find((doc) => doc.id === evidence.document_id);
                      return (
                        <div className="report-evidence-source" key={`${evidence.document_id}-${quoteIndex}`}>
                          <q>{evidence.quote}</q>
                          <div>
                            <span>
                              <FileText size={12} />
                              {source?.title || '关联来源'} · {evidence.locator}
                            </span>
                            <button
                              type="button"
                              className="text-button"
                              aria-label={`查看原文 ${source?.title || `引用 ${quoteIndex + 1}`}`}
                              onClick={() =>
                                openDocument(
                                  evidence.document_id,
                                  evidence.quote,
                                  evidence.locator,
                                  evidence.chunk_span,
                                )
                              }
                            >
                              查看原文
                              <ArrowRight size={13} />
                            </button>
                          </div>
                        </div>
                      );
                    })
                  ) : (
                    <small className="muted">未登记可定位的原文，仍需补充或核查证据。</small>
                  )}
                </article>
              );
            })
          ) : (
            <p className="small muted">本报告尚未关联可定位的证据主张。请在证据审阅中核对来源。</p>
          )}
        </section>
      )}
      <div className="report-save-bar">
        <span>
          <History size={14} />
          保存后创建新版本，原始记录保留
        </span>
        <Button
          disabled={!dirty || !body.trim() || !title.trim()}
          loading={isSaving}
          onClick={() => void saveReport()}
        >
          <Save size={15} />
          保存新版本
        </Button>
      </div>
    </section>
  );
}

export function ExperimentsView(props: ViewProps) {
  const { workspace: w } = props;
  const [creating, setCreating] = useState(false);
  const [detail, setDetail] = useState<Experiment | null>(null);
  return (
    <>
      <SectionTitle
        eyebrow="MAKE EVERY EXPERIMENT COUNT"
        title="实验记录"
        description="记录假设、配置和真实结果，让研究过程可比较、可复现。"
        actions={
          <Button onClick={() => setCreating(true)}>
            <Plus size={16} />
            记录实验
          </Button>
        }
      />
      <div className="experiment-note">
        <FlaskConical size={21} />
        <p>这里保存你实际开展的实验记录。记录实验不会自动执行训练，也不会生成未测量的指标。</p>
      </div>
      {w.experiments.length ? (
        <div className="experiment-grid">
          {[...w.experiments].reverse().map((exp, i) => (
            <button className="panel experiment-card" key={exp.id} onClick={() => setDetail(exp)}>
              <div className="experiment-card-top">
                <span className="experiment-index">
                  EXP. {String(w.experiments.length - i).padStart(3, '0')}
                </span>
                <span>{formatDate(exp.created_at)}</span>
              </div>
              <h3>{exp.title}</h3>
              <p>{exp.hypothesis || '未填写实验假设'}</p>
              <div className="metric-preview">
                {Object.entries(exp.metrics || {})
                  .slice(0, 3)
                  .map(([k, v]) => (
                    <div key={k}>
                      <span>{k}</span>
                      <strong>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</strong>
                    </div>
                  ))}
                {!Object.keys(exp.metrics || {}).length && (
                  <span className="muted small">尚未记录结果指标</span>
                )}
              </div>
              <div className="experiment-card-footer">
                <span>
                  <Code2 size={13} />
                  {Object.keys(exp.config || {}).length} 项配置
                </span>
                <span>
                  查看记录
                  <ArrowRight size={14} />
                </span>
              </div>
            </button>
          ))}
        </div>
      ) : (
        <div className="panel">
          <EmptyState
            icon={<FlaskConical size={32} />}
            title="好的实验，从明确的假设开始"
            description="保存实验条件、参数、测量指标与观察笔记。用事实判断一个想法是否成立。"
            action={
              <Button variant="secondary" onClick={() => setCreating(true)}>
                <Plus size={16} />
                添加实验记录
              </Button>
            }
          />
        </div>
      )}
      {creating && <ExperimentForm {...props} onClose={() => setCreating(false)} />}
      {detail && (
        <Modal
          wide
          title={detail.title}
          subtitle={`实验记录 · ${formatDate(detail.created_at, true)}`}
          onClose={() => setDetail(null)}
        >
          <div className="modal-body experiment-detail">
            <h3>研究假设</h3>
            <p>{detail.hypothesis || '未填写'}</p>
            <div className="form-columns">
              <div>
                <h3>实验配置</h3>
                <pre>{JSON.stringify(detail.config, null, 2)}</pre>
              </div>
              <div>
                <h3>结果指标</h3>
                <pre>{JSON.stringify(detail.metrics, null, 2)}</pre>
              </div>
            </div>
            <h3>观察与笔记</h3>
            <p className="preserve-text">{detail.notes || '未填写'}</p>
          </div>
        </Modal>
      )}
    </>
  );
}

function parseObject(value: string, label: string) {
  let object: unknown;
  try {
    object = JSON.parse(value || '{}');
  } catch {
    throw new Error(`${label}必须是有效的 JSON，例如 {"seed": 42}。`);
  }
  if (typeof object !== 'object' || object === null || Array.isArray(object))
    throw new Error(`${label}必须是 JSON 对象，不能是列表或单个值。`);
  return object;
}
function ExperimentForm({
  workspace: w,
  busy,
  perform,
  refresh,
  onClose,
}: ViewProps & { onClose: () => void }) {
  const [title, setTitle] = useState('');
  const [hypothesis, setHypothesis] = useState('');
  const [config, setConfig] = useState('{}');
  const [metrics, setMetrics] = useState('{}');
  const [notes, setNotes] = useState('');
  return (
    <Modal wide title="记录一次实验" subtitle="清楚区分实验假设、实际配置与测量结果。" onClose={onClose}>
      <form
        className="modal-body form-stack"
        onSubmit={async (e) => {
          e.preventDefault();
          const ok = await perform(
            'experiment',
            async () => {
              const parsedConfig = parseObject(config, '实验配置');
              const parsedMetrics = parseObject(metrics, '结果指标');
              await api(`/projects/${w.project.id}/experiments`, {
                method: 'POST',
                body: {
                  title: title.trim(),
                  hypothesis: hypothesis.trim(),
                  config: parsedConfig,
                  metrics: parsedMetrics,
                  notes: notes.trim(),
                },
              });
              await refresh();
            },
            '实验记录已保存',
          );
          if (ok) onClose();
        }}
      >
        <Field label="实验名称">
          <input
            required
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="例如：检索排序策略对照实验"
          />
        </Field>
        <Field label="待验证的假设">
          <textarea
            rows={3}
            value={hypothesis}
            onChange={(e) => setHypothesis(e.target.value)}
            placeholder="哪些变化预期会带来哪些可测量的结果？"
          />
        </Field>
        <div className="form-columns">
          <Field label="实验配置（JSON）" hint="记录随机种子、数据版本与参数。">
            <textarea
              className="code-input"
              rows={6}
              value={config}
              onChange={(e) => setConfig(e.target.value)}
              spellCheck={false}
            />
          </Field>
          <Field label="结果指标（JSON）" hint="只填实际测量的数值，未测量时保留 {}。">
            <textarea
              className="code-input"
              rows={6}
              value={metrics}
              onChange={(e) => setMetrics(e.target.value)}
              spellCheck={false}
            />
          </Field>
        </div>
        <Field label="观察与笔记">
          <textarea
            rows={4}
            value={notes}
            onChange={(e) => setNotes(e.target.value)}
            placeholder="异常情况、失败案例、结果解释或下一步…"
          />
        </Field>
        <div className="form-actions">
          <Button variant="secondary" onClick={onClose}>
            取消
          </Button>
          <Button type="submit" disabled={!title.trim()} loading={busy === 'experiment'}>
            保存实验
          </Button>
        </div>
      </form>
    </Modal>
  );
}

export function ChatView({
  workspace: w,
  settings,
  perform,
  refresh,
  openDocument,
  navigate,
  initialMode = 'chat',
  conversation,
}: ViewProps & { initialMode?: 'chat' | 'retrieve'; conversation?: ConversationContext }) {
  const [message, setMessage] = useState('');
  const [initialConversation] = useState(conversation?.current);
  const [restoring, setRestoring] = useState(Boolean(initialConversation?.pending_snapshot_id));
  const [restored, setRestored] = useState<SearchResponse | null>(null);
  const [restoreError, setRestoreError] = useState('');
  useEffect(() => {
    if (!initialConversation?.pending_snapshot_id) return;
    const controller = new AbortController();
    const path = '/projects/' + w.project.id + '/conversations/' + initialConversation.id + '/retrieval';
    api<(SearchResponse & { question: string; stale?: false }) | { stale: true; question: string } | null>(
      path,
      { signal: controller.signal },
    )
      .then((value) => {
        if (controller.signal.aborted || !value) return;
        setMessage(value.question);
        if (value.stale) setRestoreError('上次检索已失效，请重新检索。');
        else setRestored(value);
      })
      .catch((error) => {
        if (!controller.signal.aborted) setRestoreError(error.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setRestoring(false);
      });
    return () => controller.abort();
  }, [initialConversation, w.project.id]);
  const [mode, setMode] = useState<'chat' | 'retrieve'>(initialMode);
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [results, setResults] = useState<RetrievedChunk[] | null>(null);
  const [diagnostics, setDiagnostics] = useState(initialMode === 'retrieve');
  const [retrievalOptions, setRetrievalOptions] = useState<RetrievalOptions>({
    mode: 'bm25',
    limit: 8,
    documentIds: [],
    yearFrom: '',
    yearTo: '',
  });
  const [diagnosticSnapshot, setDiagnosticSnapshot] = useState<DiagnosticSnapshot | null>(null);
  const [isSending, setIsSending] = useState(false);
  const sendingRef = useRef(false);
  const answerConfigured = Boolean(settings?.answer_model_configured ?? settings?.model_configured);
  const optionsError = diagnostics ? validateRetrievalOptions(retrievalOptions) : '';
  const endRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (mode === 'chat') endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  }, [w.messages.length, isSending, mode]);
  async function send() {
    if (
      sendingRef.current ||
      !message.trim() ||
      (mode === 'retrieve' && optionsError) ||
      (mode === 'chat' && !answerConfigured)
    )
      return;
    const text = message.trim();
    sendingRef.current = true;
    setIsSending(true);
    try {
      const ok = await perform('chat', async () => {
        if (mode === 'chat') {
          const conversationId = await conversation?.ensureId();
          await api('/projects/' + w.project.id + '/chat', {
            method: 'POST',
            body: { message: text, conversation_id: conversationId },
          });
          await refresh();
        } else {
          setResults(null);
          setDiagnosticSnapshot(null);
          if (diagnostics) {
            const response = await api<{ results: RetrievedChunk[]; trace: RetrievalTrace }>(
              `/projects/${w.project.id}/retrieve/diagnose`,
              {
                method: 'POST',
                body: {
                  query: text,
                  limit: retrievalOptions.limit,
                  mode: retrievalOptions.mode,
                  ...(retrievalOptions.documentIds.length
                    ? { document_ids: retrievalOptions.documentIds }
                    : {}),
                  ...(retrievalOptions.yearFrom ? { year_from: Number(retrievalOptions.yearFrom) } : {}),
                  ...(retrievalOptions.yearTo ? { year_to: Number(retrievalOptions.yearTo) } : {}),
                },
              },
            );
            setResults(response.results);
            setDiagnosticSnapshot({
              trace: response.trace,
              query: text,
              options: retrievalOptions,
              documentTitles: w.documents
                .filter((doc) => retrievalOptions.documentIds.includes(doc.id))
                .map((doc) => doc.title),
            });
            return;
          }
          const response = await api<{ results: RetrievedChunk[] }>(`/projects/${w.project.id}/retrieve`, {
            method: 'POST',
            body: { query: text, limit: 8 },
          });
          setResults(response.results);
        }
      });
      if (ok && mode === 'chat') setMessage('');
    } finally {
      sendingRef.current = false;
      setIsSending(false);
    }
  }
  if (restoring)
    return (
      <div role="status" className="workspace-loading">
        正在加载对话…
      </div>
    );
  const composer = (
    <form
      className="chat-composer"
      onSubmit={(e) => {
        e.preventDefault();
        void send();
      }}
    >
      {mode === 'chat' && !answerConfigured && (
        <div className="chat-model-note">
          <span>尚未配置回答模型。</span>
          <button type="button" onClick={() => navigate('settings')}>
            模型设置
            <ArrowRight size={13} />
          </button>
        </div>
      )}
      {mode === 'chat' && settings?.local_answer_model_name && (
        <p className="small muted">本地模型 {settings.local_answer_model_name} 读取文字和相关 PDF 原页。</p>
      )}
      {mode === 'chat' && settings?.visual_answer_configured && !settings.local_answer_model_name && (
        <p className="small muted">
          含 PDF 原件时，提问会将相关原页和文字发送给 DeepSeek，可能产生 API 用量。
        </p>
      )}
      <div className="composer-input">
        <textarea
          aria-label={mode === 'chat' ? '课题问题' : '本地检索关键词'}
          maxLength={mode === 'retrieve' ? 3000 : 6000}
          rows={2}
          placeholder={mode === 'chat' ? '输入问题' : '输入关键词'}
          value={message}
          disabled={isSending}
          onChange={(e) => setMessage(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
              e.preventDefault();
              void send();
            }
          }}
        />
        <button
          type="submit"
          title="Ctrl / ⌘ + Enter"
          aria-label={mode === 'chat' ? '发送问题' : '检索资料'}
          disabled={
            !message.trim() ||
            isSending ||
            (mode === 'retrieve' && Boolean(optionsError)) ||
            (mode === 'chat' && !answerConfigured)
          }
        >
          {isSending ? (
            <LoaderCircle size={18} className="spin" />
          ) : mode === 'chat' ? (
            <Send size={18} />
          ) : (
            <Search size={18} />
          )}
        </button>
      </div>
    </form>
  );
  return (
    <>
      <div className="search-preserved" hidden={mode !== 'retrieve' || showAdvanced}>
        {restoreError && (
          <div className="notice" role="status">
            {restoreError}
            <button className="text-button" onClick={() => setRestoreError('')}>
              关闭
            </button>
          </div>
        )}
        <UnifiedSearchView
          conversation={conversation}
          restored={restored}
          workspace={w}
          perform={perform}
          openDocument={openDocument}
          query={message}
          onQueryChange={setMessage}
          onChat={() => setMode('chat')}
          modelConfigured={answerConfigured}
          onAnswerSaved={refresh}
          onSettings={() => navigate('settings')}
          onAdvanced={() => {
            setDiagnostics(true);
            setShowAdvanced(true);
          }}
        />
      </div>
      {(mode === 'chat' || showAdvanced) && (
        <>
          <SectionTitle
            title={mode === 'retrieve' ? '检索诊断' : initialMode === 'retrieve' ? '历史问答' : '课题问答'}
          />
          <div className={`chat-layout${mode === 'retrieve' ? ' retrieval-layout' : ''}`}>
            <section className="panel chat-panel">
              <div className="chat-top">
                <div className="segmented">
                  <button
                    disabled={isSending}
                    className={mode === 'chat' ? 'selected' : ''}
                    onClick={() => {
                      setShowAdvanced(false);
                      setMode('chat');
                    }}
                  >
                    <MessageSquare size={15} />
                    循证问答
                  </button>
                  <button
                    disabled={isSending}
                    onClick={() => {
                      setShowAdvanced(false);
                      setMode('retrieve');
                    }}
                  >
                    <Search size={15} />
                    {initialMode === 'retrieve' ? '返回检索问答' : '本地检索'}
                  </button>
                </div>
                {mode === 'chat' && answerConfigured && <Badge tone="green">回答模型已配置</Badge>}
              </div>
              {mode === 'retrieve' && composer}
              <div className="chat-messages" aria-live="polite">
                {mode === 'retrieve' && (
                  <>
                    <RetrievalDiagnosticControls
                      enabled={diagnostics}
                      onToggle={setDiagnostics}
                      value={retrievalOptions}
                      onChange={setRetrievalOptions}
                      documents={w.documents}
                      disabled={isSending}
                      embeddingConfigured={settings?.capabilities.semantic_search === true}
                    />
                    {diagnosticSnapshot && (
                      <RetrievalTraceSummary
                        snapshot={diagnosticSnapshot}
                        resultCount={results?.length || 0}
                      />
                    )}
                  </>
                )}
                {mode === 'chat' ? (
                  w.messages.length ? (
                    w.messages.map((m) => (
                      <article
                        key={m.id}
                        className={`chat-message ${m.role === 'user' ? 'user' : 'assistant'}`}
                      >
                        <div className="chat-avatar">{m.role === 'user' ? '我' : <BookOpen size={16} />}</div>
                        <div className="message-main">
                          <div className="message-meta">
                            <strong>{m.role === 'user' ? '你的问题' : '研究助手'}</strong>
                            <time>{formatDate(m.created_at, true)}</time>
                          </div>
                          <div className="message-content">
                            {m.role === 'user' ? <p>{m.content}</p> : <Markdown>{m.content}</Markdown>}
                          </div>
                          {m.role !== 'user' && m.verification && (
                            <div className="chat-verification" aria-label="回答证据核查">
                              <Badge
                                tone={
                                  m.verification.status === 'supported'
                                    ? 'green'
                                    : m.verification.status === 'contradicted'
                                      ? 'red'
                                      : 'amber'
                                }
                              >
                                {claimLabels[m.verification.status]}
                              </Badge>
                              <span>模型核查，需人工复核</span>
                              {m.verification.reason && <p>{m.verification.reason}</p>}
                            </div>
                          )}
                          {m.answer_trace && (
                            <div className="small muted">
                              本次向 {m.answer_trace.model || '模型'} 发送了 {m.answer_trace.image_count}{' '}
                              张论文原页。
                              {m.answer_trace.retrieval?.visual_used
                                ? '已使用页面视觉检索。'
                                : '本次未使用页面视觉检索，请留意检索提示。'}
                              {m.answer_trace.retrieval?.warnings?.map((warning) => (
                                <p key={warning}>{warning}</p>
                              ))}
                            </div>
                          )}
                          {m.citations?.length > 0 && (
                            <div className="chat-citations">
                              <span className="citation-caption">回答依据</span>
                              {m.citations.map((c, i) => (
                                <button
                                  key={`${c.document_id}-${i}`}
                                  onClick={() =>
                                    openDocument(c.document_id, c.quote, c.locator, c.chunk_span)
                                  }
                                >
                                  <span>{c.source_id || i + 1}</span>
                                  <div>
                                    <strong>
                                      {w.documents.find((d) => d.id === c.document_id)?.title || '来源资料'}
                                    </strong>
                                    <small>{c.locator}</small>
                                  </div>
                                  <ArrowRight size={14} />
                                </button>
                              ))}
                            </div>
                          )}
                          {Boolean(m.visual_references?.length) && (
                            <div className="chat-citations">
                              <span className="citation-caption">视觉依据 · 原页定位，不代表内容已核实</span>
                              {m.visual_references?.map((ref) => (
                                <details key={ref.source_id}>
                                  <summary>
                                    [{ref.source_id}] {ref.title} · 第 {ref.page_number} 页
                                  </summary>
                                  <PagePreview
                                    projectId={w.project.id}
                                    result={ref}
                                    expectedPdfSha256={ref.pdf_sha256}
                                    expectedImageSha256={ref.image_sha256}
                                  />
                                </details>
                              ))}
                            </div>
                          )}
                        </div>
                      </article>
                    ))
                  ) : (
                    <div className="chat-welcome">
                      <h2>暂无问答记录</h2>
                    </div>
                  )
                ) : results === null ? (
                  <EmptyState icon={<Search size={30} />} title="输入关键词检索原文" />
                ) : results.length ? (
                  <div className="retrieval-results">
                    {results.map((r, i) => (
                      <button
                        className="retrieval-result"
                        key={r.id}
                        onClick={() => openDocument(r.document_id, r.text, r.locator)}
                      >
                        <div>
                          <Badge>相关片段 {i + 1}</Badge>
                          <small>排序分数 {formatRetrievalScore(r.score)}</small>
                        </div>
                        <h3>{r.title}</h3>
                        <p>{r.text}</p>
                        {diagnosticSnapshot && (
                          <RetrievalRanks result={r} mode={diagnosticSnapshot.trace.mode} />
                        )}
                        <span>
                          {r.locator}
                          <ArrowRight size={14} />
                        </span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <EmptyState icon={<Search size={28} />} title="未找到相关资料片段" />
                )}
                {isSending && (
                  <div className="chat-pending" role="status">
                    <LoaderCircle size={16} className="spin" />
                    {mode === 'chat' ? '正在结合资料生成回答…' : '正在检索资料片段…'}
                  </div>
                )}
                <div ref={endRef} />
              </div>
              {mode === 'chat' && composer}
            </section>
            <aside className="chat-context panel">
              <div className="panel-heading">
                <h2>
                  <Layers3 size={17} />
                  当前上下文
                </h2>
              </div>
              <div className="chat-context-body">
                <h3>{w.project.title}</h3>
                <p>{w.project.question}</p>
                <div className="context-counts">
                  <button onClick={() => navigate('documents')}>
                    <BookOpen size={16} />
                    <span>研究资料</span>
                    <strong>{w.documents.length}</strong>
                  </button>
                </div>
              </div>
            </aside>
          </div>
        </>
      )}
    </>
  );
}
