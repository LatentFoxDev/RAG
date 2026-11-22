import { useEffect, useRef, useState } from 'react';
import {
  ArrowDownToLine,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  Clock3,
  Code2,
  FileText,
  FileCheck2,
  FlaskConical,
  History,
  Layers3,
  LoaderCircle,
  MessageSquare,
  Pause,
  Pencil,
  Play,
  Plus,
  Save,
  Search,
  Send,
  Settings2,
  Sparkles,
  Square,
  Workflow,
  XCircle,
} from 'lucide-react';
import { api, download, formatDate } from './api';
import { Badge, Button, EmptyState, Field, Markdown, Modal, SectionTitle } from './components';
import type { ViewProps } from './context';
import type { Experiment, FollowupStrategy, Report, Run, RetrievedChunk, RetrievalTrace } from './types';
import { claimLabels } from './KnowledgeViews';
import { UnifiedSearchView } from './UnifiedSearchView';
import { PagePreview } from './MultimodalView';
import {
  RetrievalDiagnosticControls,
  RetrievalRanks,
  RetrievalTraceSummary,
  formatRetrievalScore,
  validateRetrievalOptions,
} from './RetrievalDiagnostics';
import type { DiagnosticSnapshot, RetrievalOptions } from './RetrievalDiagnostics';

const runLabels: Record<Run['status'], string> = {
  queued: '等待开始',
  running: '调研中',
  paused: '已暂停',
  completed: '已完成',
  failed: '未完成',
  cancelled: '已取消',
};
const followupLabels: Record<FollowupStrategy, string> = {
  gap_driven: '发现缺口时补检',
  query_driven: '按模型建议补检',
  never: '不补检',
};
const followupReasonLabels: Record<string, string> = {
  policy_never: '策略设置为不补检',
  round_limit: '已达到补检次数上限',
  no_gap: '模型没有列出待核查的证据缺口',
  invalid_query: '没有有效的新检索查询',
  duplicate_query: '建议查询与已尝试的查询重复',
  insufficient_budget: '剩余调用预算需留给核验与写作',
  evidence_gap: '发现证据缺口且预算允许',
  suggested_query: '模型建议了有效的新查询',
  legacy_followup: '按历史任务的补检规则继续',
  no_new_evidence: '上一轮补检没有找到新的资料片段',
};
const stageLabels: Record<string, string> = {
  queued: '排队中',
  planning: '规划研究',
  plan: '规划研究',
  search: '检索资料',
  searching: '检索资料',
  retrieval: '检索证据',
  retrieving: '检索证据',
  retrieve: '检索证据',
  collecting: '收集资料',
  analyze: '分析证据',
  analysis: '分析证据',
  analyzing: '分析证据',
  verification: '核验主张',
  verify: '核验主张',
  verifying: '核验主张',
  writing: '撰写报告',
  report: '整理报告',
  memory: '更新记忆',
  completed: '已完成',
  complete: '已完成',
  failed: '未完成',
  paused: '已暂停',
  cancelled: '已取消',
  initializing: '准备研究',
  synthesis: '综合分析',
  review: '核验主张',
  finalize: '整理结果',
};
function stageName(stage: string) {
  return stageLabels[stage] || stage || '准备中';
}

export function ResearchView({ workspace: w, settings, busy, perform, refresh, navigate }: ViewProps) {
  const [creating, setCreating] = useState(false);
  const [selected, setSelected] = useState('');
  const run = w.runs.find((r) => r.id === selected) || w.runs[w.runs.length - 1];
  async function control(action: 'pause' | 'resume' | 'cancel') {
    if (!run) return;
    await perform(
      `run-${action}`,
      async () => {
        await api(`/projects/${w.project.id}/runs/${run.id}/${action}`, { method: 'POST' });
        await refresh();
      },
      action === 'pause'
        ? '已请求暂停，当前步骤完成后暂停'
        : action === 'resume'
          ? '已请求继续任务'
          : '已请求取消任务',
    );
  }
  return (
    <>
      <SectionTitle
        eyebrow="A CLEAR PATH THROUGH COMPLEXITY"
        title="调研任务"
        description="模型提出研究计划和证据缺口；程序按检索策略、预算与停止条件执行。"
        actions={
          <Button onClick={() => setCreating(true)}>
            <Plus size={16} />
            新建调研
          </Button>
        }
      />
      <SchedulePanel workspace={w} settings={settings} busy={busy} perform={perform} refresh={refresh} />
      {!w.runs.length ? (
        <div className="panel research-empty">
          <div className="workflow-illustration" aria-hidden="true">
            <span>
              <Search size={25} />
            </span>
            <i />
            <span>
              <Layers3 size={25} />
            </span>
            <i />
            <span>
              <FileText size={25} />
            </span>
          </div>
          <EmptyState
            icon={<Workflow size={30} />}
            title="创建一次调研任务"
            description="设定调研目标和调用预算，Agent 会规划检索、分析证据、整理报告。你可以随时查看进度或暂停任务。"
            action={
              <Button onClick={() => setCreating(true)}>
                <Sparkles size={16} />
                开始第一轮调研
              </Button>
            }
          />
        </div>
      ) : (
        <div className="run-layout">
          <aside className="run-list panel">
            <div className="panel-heading">
              <h2>任务记录</h2>
              <span className="count-label">{w.runs.length}</span>
            </div>
            {[...w.runs].reverse().map((r) => (
              <button
                key={r.id}
                className={`run-list-item ${r.id === run?.id ? 'selected' : ''}`}
                onClick={() => setSelected(r.id)}
              >
                <Badge
                  tone={
                    r.status === 'completed'
                      ? 'green'
                      : r.status === 'failed'
                        ? 'red'
                        : r.status === 'running'
                          ? 'green'
                          : 'neutral'
                  }
                >
                  {runLabels[r.status]}
                </Badge>
                <strong>{r.question}</strong>
                <small>{formatDate(r.created_at, true)}</small>
              </button>
            ))}
          </aside>
          {run && (
            <section className="panel run-detail">
              <div className="run-detail-top">
                <div>
                  <Badge
                    tone={
                      run.status === 'failed'
                        ? 'red'
                        : run.status === 'running' || run.status === 'completed'
                          ? 'green'
                          : 'neutral'
                    }
                  >
                    {run.status === 'running' && <LoaderCircle size={12} className="spin" />}
                    {runLabels[run.status]}
                  </Badge>
                  <h2>{run.question}</h2>
                  <p>
                    创建于 {formatDate(run.created_at, true)} ·{' '}
                    {run.mode === 'update'
                      ? '更新已有研究'
                      : run.mode === 'experiment'
                        ? '实验方案'
                        : '专题调研'}
                    {' · '}补检策略：{followupLabels[run.followup_strategy || 'gap_driven']}
                    {run.followup_strategy !== 'never' && ` · 最多补检 ${run.max_followups ?? 1} 次`}
                  </p>
                </div>
              </div>
              <div className="run-controls">
                <span className={`live-stage ${run.status === 'running' ? 'is-live' : ''}`}>
                  <span />
                  {stageName(run.stage)}
                </span>
                <div>
                  {['running', 'queued'].includes(run.status) && (
                    <Button
                      variant="secondary"
                      loading={busy === 'run-pause'}
                      onClick={() => void control('pause')}
                    >
                      <Pause size={14} />
                      暂停
                    </Button>
                  )}
                  {run.status === 'paused' && (
                    <Button loading={busy === 'run-resume'} onClick={() => void control('resume')}>
                      <Play size={14} />
                      继续
                    </Button>
                  )}
                  {['running', 'queued', 'paused'].includes(run.status) && (
                    <Button
                      variant="ghost"
                      loading={busy === 'run-cancel'}
                      onClick={() => void control('cancel')}
                    >
                      <Square size={13} />
                      取消任务
                    </Button>
                  )}
                  {run.report_id && (
                    <Button variant="secondary" onClick={() => navigate('reports')}>
                      <FileText size={14} />
                      查看报告
                    </Button>
                  )}
                </div>
              </div>
              <div className="run-stats">
                <div>
                  <span>模型调用</span>
                  <strong>
                    {run.model_calls ?? 0}
                    <small>次</small>
                  </strong>
                </div>
                <div>
                  <span>Token 使用</span>
                  <strong>{(run.tokens_used ?? 0).toLocaleString()}</strong>
                </div>
                <div>
                  <span>最近更新</span>
                  <strong className="date-value">{formatDate(run.updated_at, true)}</strong>
                </div>
              </div>
              {run.error && (
                <div className="run-error" role="alert">
                  <XCircle size={18} />
                  <div>
                    <strong>任务未能完成</strong>
                    <p>{run.error}</p>
                    <small>已保存的资料和记录仍然保留。解决问题后可创建新任务。</small>
                  </div>
                </div>
              )}
              {!!run.followup_decisions?.length && (
                <section className="run-plan agent-decisions" aria-label="Agent 决策">
                  <h3>
                    <Search size={17} />
                    Agent 决策
                  </h3>
                  <p className="small muted">
                    模型提出缺口与查询，程序根据策略、查询去重和剩余预算决定是否补检。
                  </p>
                  <ol>
                    {run.followup_decisions.map((decision) => (
                      <li key={decision.id}>
                        <span>{String(decision.round).padStart(2, '0')}</span>
                        <p>
                          <strong>
                            第 {decision.round} 轮 ·{' '}
                            {decision.action === 'gather' ? '继续补检' : '停止补检，转入核验'}
                          </strong>
                          {' · '}
                          {followupReasonLabels[decision.reason] || '详见执行记录'}
                          <br />
                          模型列出的缺口：{decision.gap_count} 个 · 剩余调用预算：
                          {decision.remaining_model_calls} 次
                          {typeof decision.new_evidence_count === 'number' &&
                            ` · 新增资料片段：${decision.new_evidence_count} 个`}
                        </p>
                      </li>
                    ))}
                  </ol>
                  <p className="small muted">缺口由模型提出，新增片段也需要核对是否真正支持结论。</p>
                </section>
              )}
              <div className="run-plan">
                <h3>
                  <Workflow size={17} />
                  研究计划
                </h3>
                {run.plan?.length ? (
                  <ol>
                    {run.plan.map((item, i) => (
                      <li key={i}>
                        <span>{String(i + 1).padStart(2, '0')}</span>
                        <p>{item}</p>
                      </li>
                    ))}
                  </ol>
                ) : (
                  <p className="muted">计划将在规划步骤完成后显示。</p>
                )}
              </div>
              <div className="run-timeline">
                <h3>
                  <History size={17} />
                  执行记录<span>{run.events?.length || 0} 个事件</span>
                </h3>
                {run.events?.length ? (
                  <ol>
                    {[...run.events].reverse().map((event, i) => (
                      <li key={`${event.time}-${i}`}>
                        <span className="timeline-dot" />
                        <div>
                          <strong>{stageName(event.stage)}</strong>
                          <time>{formatDate(event.time, true)}</time>
                          <p>{event.message}</p>
                        </div>
                      </li>
                    ))}
                  </ol>
                ) : (
                  <p className="muted">等待任务产生进度记录…</p>
                )}
              </div>
            </section>
          )}
        </div>
      )}
      {creating && (
        <NewRun
          projectQuestion={w.project.question}
          configured={Boolean(settings?.model_configured)}
          loading={busy === 'new-run'}
          onClose={() => setCreating(false)}
          openSettings={() => {
            setCreating(false);
            navigate('settings');
          }}
          onSubmit={async (body) => {
            const ok = await perform(
              'new-run',
              async () => {
                const r = await api<Run>(`/projects/${w.project.id}/runs`, { method: 'POST', body });
                await refresh();
                setSelected(r.id);
              },
              '调研任务已提交',
            );
            if (ok) setCreating(false);
          }}
        />
      )}
    </>
  );
}

function SchedulePanel({
  workspace: w,
  settings,
  busy,
  perform,
  refresh,
}: Pick<ViewProps, 'workspace' | 'settings' | 'busy' | 'perform' | 'refresh'>) {
  const schedule = w.schedules?.[0];
  const [enabled, setEnabled] = useState(schedule?.enabled || false);
  const [hours, setHours] = useState(schedule?.interval_hours || 24);
  const [question, setQuestion] = useState(schedule?.question || w.project.question);
  const [web, setWeb] = useState(schedule?.allow_web || false);
  const [calls, setCalls] = useState(schedule?.max_model_calls || 12);
  return (
    <details className="panel schedule-panel">
      <summary>
        <span>
          <Clock3 size={17} />
          定期更新研究
        </span>
        <Badge tone={schedule?.enabled ? 'green' : 'neutral'}>
          {schedule?.enabled ? '已启用' : schedule ? '已关闭' : '默认关闭'}
        </Badge>
        <ChevronDown size={15} />
      </summary>
      <form
        className="form-stack"
        onSubmit={async (e) => {
          e.preventDefault();
          await perform(
            'schedule',
            async () => {
              await api(`/projects/${w.project.id}/schedule`, {
                method: 'PUT',
                body: {
                  enabled,
                  interval_hours: hours,
                  question: question.trim(),
                  allow_web: web,
                  max_model_calls: calls,
                },
              });
              await refresh();
            },
            enabled ? '定期更新已启用' : '定期更新已关闭',
          );
        }}
      >
        <p className="small muted">
          仅在本地服务持续运行时触发。每次更新会调用配置的模型，并可能消耗 API
          额度；启用前请确认间隔与调用预算。
        </p>
        <label className="checkbox-row">
          <input type="checkbox" checked={enabled} onChange={(e) => setEnabled(e.target.checked)} />
          <span>
            <strong>启用定期更新</strong>
            <small>
              {schedule?.next_run_at && schedule.enabled
                ? `下次计划时间：${formatDate(schedule.next_run_at, true)}`
                : '关闭时不会自动创建调研任务。'}
            </small>
          </span>
        </label>
        <Field label="定期更新的问题">
          <textarea rows={2} required value={question} onChange={(e) => setQuestion(e.target.value)} />
        </Field>
        <div className="form-columns">
          <Field label="更新间隔（小时）">
            <input
              type="number"
              required
              min={6}
              max={720}
              value={hours}
              onChange={(e) => setHours(Number(e.target.value))}
            />
          </Field>
          <Field label="每次最多模型调用">
            <input
              type="number"
              required
              min={4}
              max={20}
              value={calls}
              onChange={(e) => setCalls(Number(e.target.value))}
            />
          </Field>
        </div>
        <label className="checkbox-row">
          <input type="checkbox" checked={web} onChange={(e) => setWeb(e.target.checked)} />
          <span>
            <strong>更新时允许联网检索</strong>
          </span>
        </label>
        {enabled && !settings?.model_configured && (
          <p className="small muted">主模型尚未配置，请先配置模型后启用。</p>
        )}
        <div className="schedule-actions">
          <Button
            type="submit"
            variant="secondary"
            loading={busy === 'schedule'}
            disabled={!question.trim() || (enabled && !settings?.model_configured)}
          >
            <Save size={14} />
            保存更新设置
          </Button>
        </div>
      </form>
    </details>
  );
}

function NewRun({
  projectQuestion,
  configured,
  loading,
  onClose,
  openSettings,
  onSubmit,
}: {
  projectQuestion: string;
  configured: boolean;
  loading: boolean;
  onClose: () => void;
  openSettings: () => void;
  onSubmit: (body: object) => Promise<void>;
}) {
  const [question, setQuestion] = useState(projectQuestion);
  const [mode, setMode] = useState('research');
  const [sources, setSources] = useState(6);
  const [calls, setCalls] = useState(12);
  const [web, setWeb] = useState(false);
  const [followupStrategy, setFollowupStrategy] = useState<FollowupStrategy>('gap_driven');
  const [maxFollowups, setMaxFollowups] = useState(1);
  return (
    <Modal
      title="规划新一轮调研"
      subtitle="给 Agent 一个具体问题，同时明确研究边界与预算。"
      onClose={onClose}
    >
      <form
        className="modal-body form-stack"
        onSubmit={(e) => {
          e.preventDefault();
          void onSubmit({
            question: question.trim(),
            mode,
            max_sources: sources,
            max_model_calls: calls,
            allow_web: web,
            followup_strategy: followupStrategy,
            max_followups: maxFollowups,
          });
        }}
      >
        <Field label="本轮研究问题">
          <textarea
            required
            rows={4}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="具体描述这次调研想回答的问题…"
          />
        </Field>
        <Field label="任务类型">
          <select value={mode} onChange={(e) => setMode(e.target.value)}>
            <option value="research">专题调研 · 综合分析已有资料</option>
            <option value="update">研究更新 · 在现有记忆上继续</option>
            <option value="experiment">实验方案 · 形成可检验的设计</option>
          </select>
        </Field>
        <Field label="补充检索策略" hint="补检受次数、模型调用预算和查询去重约束。">
          <select
            value={followupStrategy}
            onChange={(e) => setFollowupStrategy(e.target.value as FollowupStrategy)}
          >
            <option value="gap_driven">发现缺口时补检（默认）</option>
            <option value="query_driven">按模型建议补检</option>
            <option value="never">不进行补检</option>
          </select>
        </Field>
        <p className="small muted">
          “发现缺口”要求模型列出缺口；“按模型建议”不要求缺口，但仍需要有效的新查询，并非固定执行补检。相同预算上限不代表实际消耗相同。
        </p>
        <Field label="最多补检次数" hint="多轮补检没有新片段时会提前停止，仍需为核验与写作预留预算。">
          <select
            value={maxFollowups}
            disabled={followupStrategy === 'never'}
            onChange={(e) => setMaxFollowups(Number(e.target.value))}
          >
            <option value={0}>0 次</option>
            <option value={1}>1 次（默认）</option>
            <option value={2}>2 次</option>
            <option value={3}>3 次</option>
          </select>
        </Field>
        <div className="form-columns">
          <Field label="最多参考资料数">
            <input
              type="number"
              min={1}
              max={20}
              required
              value={sources}
              onChange={(e) => setSources(Number(e.target.value))}
            />
          </Field>
          <Field label="最多模型调用次数">
            <input
              type="number"
              min={4}
              max={40}
              required
              value={calls}
              onChange={(e) => setCalls(Number(e.target.value))}
            />
          </Field>
        </div>
        <label className="checkbox-row">
          <input type="checkbox" checked={web} onChange={(e) => setWeb(e.target.checked)} />
          <span>
            <strong>允许联网检索论文</strong>
            <small>关闭时仅使用当前课题已有资料。</small>
          </span>
        </label>
        <p className="small muted">使用预算可限制单次任务调用量。模型请求的费用由你配置的服务提供方计算。</p>
        {!configured && (
          <div className="info-box amber">
            <Sparkles size={18} />
            <p>主模型尚未配置。请先配置模型后再启动调研；已有资料与记忆仍可正常管理。</p>
          </div>
        )}
        <div className="form-actions">
          <Button variant="secondary" onClick={onClose}>
            暂不开始
          </Button>
          {configured ? (
            <Button type="submit" loading={loading} disabled={!question.trim()}>
              <Play size={15} />
              启动调研
            </Button>
          ) : (
            <Button onClick={openSettings}>
              <Settings2 size={15} />
              查看模型设置
            </Button>
          )}
        </div>
      </form>
    </Modal>
  );
}

export function ReportsView(props: ViewProps) {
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
            title="把阶段发现，写成一份有据可查的报告"
            description="完成调研任务后，生成的报告会出现在这里。你可以继续编辑内容，并导出 Markdown、HTML、Word 或 PDF。"
            action={
              <Button variant="secondary" onClick={() => props.navigate('research')}>
                <Workflow size={16} />
                前往调研任务
              </Button>
            }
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
}: ViewProps & { report: Report; onSaved: (id: string) => void }) {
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
}: ViewProps & { initialMode?: 'chat' | 'retrieve' }) {
  const [message, setMessage] = useState('');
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
      (mode === 'chat' && !settings?.model_configured)
    )
      return;
    const text = message.trim();
    sendingRef.current = true;
    setIsSending(true);
    try {
      const ok = await perform('chat', async () => {
        if (mode === 'chat') {
          await api(`/projects/${w.project.id}/chat`, { method: 'POST', body: { message: text } });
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
  const composer = (
    <form
      className="chat-composer"
      onSubmit={(e) => {
        e.preventDefault();
        void send();
      }}
    >
      {mode === 'chat' && !settings?.model_configured && (
        <div className="chat-model-note">
          <span>问答需要配置主模型；也可以切换到本地检索。</span>
          <button type="button" onClick={() => navigate('settings')}>
            模型设置
            <ArrowRight size={13} />
          </button>
        </div>
      )}
      {mode === 'chat' && settings?.visual_answer_configured && (
        <p className="small muted">
          含 PDF 原件时，提问会将相关原页和文字发送给 DeepSeek，可能产生 API 用量。
        </p>
      )}
      <div className="composer-input">
        <textarea
          aria-label={mode === 'chat' ? '课题问题' : '本地检索关键词'}
          maxLength={mode === 'retrieve' ? 3000 : 6000}
          rows={2}
          placeholder={mode === 'chat' ? '向当前课题提问…' : '输入关键词，检索已保存的原文…'}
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
          aria-label={mode === 'chat' ? '发送问题' : '检索资料'}
          disabled={
            !message.trim() ||
            isSending ||
            (mode === 'retrieve' && Boolean(optionsError)) ||
            (mode === 'chat' && !settings?.model_configured)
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
      <div className="composer-footer">
        <span>仅使用当前课题的资料上下文</span>
        <span>Ctrl / ⌘ + Enter 发送</span>
      </div>
    </form>
  );
  return (
    <>
      <div className="search-preserved" hidden={mode !== 'retrieve' || showAdvanced}>
        <UnifiedSearchView
          workspace={w}
          perform={perform}
          openDocument={openDocument}
          query={message}
          onQueryChange={setMessage}
          onChat={() => setMode('chat')}
          onAnswerSaved={refresh}
          modelConfigured={Boolean(settings?.model_configured)}
          onAdvanced={() => {
            setDiagnostics(true);
            setShowAdvanced(true);
          }}
        />
      </div>
      {(mode === 'chat' || showAdvanced) && (
        <>
          <SectionTitle
            eyebrow="THINK WITH YOUR SOURCES"
            title={mode === 'retrieve' ? '检索诊断' : initialMode === 'retrieve' ? '历史问答' : '课题问答'}
            description={
              mode === 'retrieve'
                ? '选择检索方式，查看命中的原文、各路排名与融合结果。'
                : '根据当前课题资料回答问题，并核对回答中的引用。'
            }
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
                    className={mode === 'retrieve' ? 'selected' : ''}
                    onClick={() => {
                      setShowAdvanced(false);
                      setMode('retrieve');
                    }}
                  >
                    <Search size={15} />
                    本地检索
                  </button>
                  {initialMode === 'retrieve' && (
                    <button
                      disabled={isSending}
                      onClick={() => {
                        setShowAdvanced(false);
                        setMode('retrieve');
                      }}
                    >
                      返回检索问答
                    </button>
                  )}
                </div>
                <Badge tone={mode === 'retrieve' || settings?.model_configured ? 'green' : 'amber'}>
                  {mode === 'retrieve'
                    ? '无需主模型'
                    : settings?.model_configured
                      ? '主模型已配置'
                      : '主模型未配置'}
                </Badge>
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
                        <div className="chat-avatar">{m.role === 'user' ? '我' : <Sparkles size={16} />}</div>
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
                      <span className="chat-welcome-symbol">
                        <Sparkles size={30} />
                      </span>
                      <h2>根据课题资料提问</h2>
                      <p>从一个具体问题开始，围绕已有研究资料进行讨论。</p>
                      <div className="prompt-suggestions">
                        {[
                          '现有资料对核心研究问题提供了哪些证据？',
                          '哪些结论仍然缺少支持？',
                          '当前研究存在哪些相互矛盾的观点？',
                        ].map((q) => (
                          <button key={q} onClick={() => setMessage(q)}>
                            {q}
                            <ArrowRight size={14} />
                          </button>
                        ))}
                      </div>
                    </div>
                  )
                ) : results === null ? (
                  <EmptyState
                    icon={<Search size={30} />}
                    title="直接搜索当前课题的原文"
                    description="本地检索不需要主模型。输入关键词即可查看相关资料片段。"
                  />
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
                  <EmptyState
                    icon={<Search size={28} />}
                    title="未找到相关资料片段"
                    description="尝试更直接的关键词，或先在资料库添加相关原文。"
                  />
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
                <Badge tone="green">{w.project.title.includes('示例') ? '教学示例' : '当前课题'}</Badge>
                <h3>{w.project.title}</h3>
                <p>{w.project.question}</p>
                <div className="context-counts">
                  <button onClick={() => navigate('documents')}>
                    <BookOpen size={16} />
                    <span>研究资料</span>
                    <strong>{w.documents.length}</strong>
                  </button>
                  <button onClick={() => navigate('memory')}>
                    <Layers3 size={16} />
                    <span>有效记忆</span>
                    <strong>{w.memories.filter((m) => m.status === 'active').length}</strong>
                  </button>
                </div>
                <div className="context-reminder">
                  <CheckCircle2 size={18} />
                  <p>回答中的引文可以点击查看原始片段。对重要结论，请结合原文再次核实。</p>
                </div>
              </div>
            </aside>
          </div>
        </>
      )}
    </>
  );
}
