import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ArrowDownToLine,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  CircleHelp,
  Database,
  FileCheck2,
  FileText,
  FlaskConical,
  Layers3,
  LayoutDashboard,
  Leaf,
  LoaderCircle,
  Menu,
  Plus,
  Search,
  Settings2,
  Sparkles,
  Workflow,
  X,
  AlertCircle,
  ExternalLink,
  PanelLeftClose,
  RefreshCw,
  Table2,
} from 'lucide-react';
import { api, download, formatDate, safeUrl, TOKEN_KEY } from './api';
import { Badge, Button, EmptyState, Field, Modal, SectionTitle } from './components';
import type { DocumentSelection, ViewProps } from './context';
import type { EvidenceSpan, Project, Run, Settings, View, Workspace } from './types';
import { locateEvidence } from './evidenceLocation';
import { DocumentsView, EvidenceView, MemoryView } from './KnowledgeViews';
import { ChatView, ExperimentsView, ReportsView, ResearchView } from './ResearchViews';
import { ComparisonView } from './ComparisonView';

const primaryNavigation: { id: View; label: string; icon: typeof LayoutDashboard }[] = [
  { id: 'chat', label: '检索问答', icon: Search },
  { id: 'documents', label: '资料库', icon: BookOpen },
];
const advancedNavigation: { id: View; label: string; icon: typeof LayoutDashboard }[] = [
  { id: 'overview', label: '课题概览', icon: LayoutDashboard },
  { id: 'research', label: '调研任务', icon: Workflow },
  { id: 'compare', label: '论文对比', icon: Table2 },
  { id: 'evidence', label: '证据审阅', icon: FileCheck2 },
  { id: 'memory', label: '研究记忆', icon: Layers3 },
  { id: 'reports', label: '研究报告', icon: FileText },
  { id: 'experiments', label: '实验记录', icon: FlaskConical },
];
const navigation = [...primaryNavigation, ...advancedNavigation];

export default function App() {
  const [projects, setProjects] = useState<Project[]>([]);
  const [selected, setSelected] = useState(() => localStorage.getItem('research-agent-project') || '');
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const [workspace, setWorkspace] = useState<Workspace | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [view, setView] = useState<View>('chat');
  const [advancedOpen, setAdvancedOpen] = useState(false);
  const [loading, setLoading] = useState(true);
  const [workspaceLoading, setWorkspaceLoading] = useState(false);
  const [busy, setBusy] = useState('');
  const [notice, setNotice] = useState<{ text: string; error: boolean } | null>(null);
  const [projectModal, setProjectModal] = useState<'new' | 'edit' | null>(null);
  const [documentSelection, setDocumentSelection] = useState<DocumentSelection | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [demoConfirm, setDemoConfirm] = useState(false);
  const unsavedChanges = useRef<(() => boolean) | null>(null);
  const [pendingNavigation, setPendingNavigation] = useState<(() => void) | null>(null);
  const pollError = useRef(false);

  const registerUnsavedChanges = useCallback((check: () => boolean) => {
    unsavedChanges.current = check;
    return () => {
      if (unsavedChanges.current === check) unsavedChanges.current = null;
    };
  }, []);
  const requestNavigation = useCallback((action: () => void) => {
    if (unsavedChanges.current?.()) setPendingNavigation(() => action);
    else action();
  }, []);

  const perform = useCallback(async (key: string, task: () => Promise<unknown>, success?: string) => {
    setBusy(key);
    window.dispatchEvent(new Event('research-action'));
    try {
      await task();
      if (success) setNotice({ text: success, error: false });
      return true;
    } catch (error) {
      const text = error instanceof Error ? error.message : '操作未完成，请重试。';
      if (document.querySelector('dialog[open]'))
        window.dispatchEvent(new CustomEvent('research-error', { detail: text }));
      else setNotice({ text, error: true });
      return false;
    } finally {
      setBusy('');
    }
  }, []);

  const bootstrap = useCallback(async () => {
    setLoading(true);
    try {
      const [config, list] = await Promise.all([api<Settings>('/settings'), api<Project[]>('/projects')]);
      setSettings(config);
      setProjects(list);
      const existing = list.find((p) => p.id === selectedRef.current);
      if (existing) {
        const data = await api<Workspace>(`/projects/${existing.id}/workspace`);
        if (selectedRef.current === existing.id) setWorkspace(data);
      } else setSelected(list.find((p) => !p.archived)?.id || '');
    } catch (error) {
      setSettings(null);
      setNotice({ text: error instanceof Error ? error.message : '连接未完成', error: true });
    } finally {
      setLoading(false);
    }
  }, []);
  useEffect(() => {
    void bootstrap();
  }, [bootstrap]);

  const refresh = useCallback(async () => {
    const id = selectedRef.current;
    if (!id) return;
    const data = await api<Workspace>(`/projects/${id}/workspace`);
    if (id === selectedRef.current) {
      setWorkspace(data);
      setProjects((prev) => prev.map((p) => (p.id === id ? data.project : p)));
    }
  }, []);

  useEffect(() => {
    setWorkspace(null);
    setDocumentSelection(null);
    pollError.current = false;
    if (!selected) return;
    localStorage.setItem('research-agent-project', selected);
    const controller = new AbortController();
    setWorkspaceLoading(true);
    api<Workspace>(`/projects/${selected}/workspace`, { signal: controller.signal })
      .then(setWorkspace)
      .catch((error) => {
        if (!controller.signal.aborted) setNotice({ text: error.message, error: true });
      })
      .finally(() => {
        if (!controller.signal.aborted) setWorkspaceLoading(false);
      });
    return () => controller.abort();
  }, [selected]);

  const activeRunIds =
    workspace?.runs
      .filter((r) => ['queued', 'running', 'paused'].includes(r.status))
      .map((r) => r.id)
      .join(',') || '';
  useEffect(() => {
    if (!selected || !activeRunIds) return;
    let stopped = false;
    let fetching = false;
    const interval = window.setInterval(async () => {
      if (fetching || document.hidden) return;
      fetching = true;
      try {
        const runs = await Promise.all(
          activeRunIds.split(',').map((id) => api<Run>(`/projects/${selected}/runs/${id}`)),
        );
        if (stopped) return;
        setWorkspace((prev) =>
          prev?.project.id === selected
            ? { ...prev, runs: prev.runs.map((r) => runs.find((x) => x.id === r.id) || r) }
            : prev,
        );
        if (runs.some((r) => ['completed', 'failed', 'cancelled'].includes(r.status))) await refresh();
        pollError.current = false;
      } catch (error) {
        if (!stopped && !pollError.current) {
          setNotice({
            text: `任务进度暂未更新：${error instanceof Error ? error.message : '连接异常'}`,
            error: true,
          });
          pollError.current = true;
        }
      } finally {
        fetching = false;
      }
    }, 2500);
    return () => {
      stopped = true;
      window.clearInterval(interval);
    };
  }, [selected, activeRunIds, refresh]);

  const scheduleEnabled = workspace?.schedules?.some((schedule) => schedule.enabled) || false;
  useEffect(() => {
    if (!selected || !scheduleEnabled) return;
    let fetching = false;
    const interval = window.setInterval(async () => {
      if (fetching || document.hidden) return;
      fetching = true;
      try {
        await refresh();
      } catch (error) {
        if (!pollError.current) {
          setNotice({
            text: `定期更新状态暂不可用：${error instanceof Error ? error.message : '连接异常'}`,
            error: true,
          });
          pollError.current = true;
        }
      } finally {
        fetching = false;
      }
    }, 30_000);
    return () => window.clearInterval(interval);
  }, [selected, scheduleEnabled, refresh]);

  useEffect(() => {
    if (!notice || notice.error) return;
    const timer = window.setTimeout(() => setNotice(null), 6000);
    return () => clearTimeout(timer);
  }, [notice]);

  function navigate(next: View) {
    if (next === view) {
      setSidebarOpen(false);
      return;
    }
    requestNavigation(() => {
      setView(next);
      setAdvancedOpen(advancedNavigation.some((item) => item.id === next));
      setSidebarOpen(false);
      window.scrollTo({ top: 0, behavior: 'instant' });
    });
  }
  function openDocument(id: string, quote?: string, locator?: string, span?: EvidenceSpan) {
    const doc = workspace?.documents.find((d) => d.id === id);
    if (doc) setDocumentSelection({ document: doc, quote, locator, span });
    else setNotice({ text: '引用关联的资料当前不可用，请刷新课题后重试。', error: true });
  }
  const props: ViewProps | null = workspace
    ? {
        workspace,
        settings,
        busy,
        perform,
        refresh,
        navigate,
        openDocument,
        requestNavigation,
        registerUnsavedChanges,
      }
    : null;
  const currentTitle = navigation.find((n) => n.id === view)?.label || '设置与备份';
  const pendingClaims = workspace?.claims.filter((c) => c.reviewed_by !== 'human').length || 0;

  async function loadDemo() {
    const success = await perform(
      'demo',
      async () => {
        const result = await api<{ project_id: string }>('/demo', { method: 'POST' });
        setProjects(await api<Project[]>('/projects'));
        setSelected(result.project_id);
        setView('chat');
      },
      '教学示例已载入。示例内容仅供体验流程。',
    );
    if (success) setDemoConfirm(false);
  }

  return (
    <div className="app-shell">
      <a className="skip-link" href="#main-content">
        跳到主要内容
      </a>
      {sidebarOpen && (
        <button className="sidebar-scrim" aria-label="关闭导航" onClick={() => setSidebarOpen(false)} />
      )}
      <aside
        id="workspace-navigation"
        className={`sidebar ${sidebarOpen ? 'is-open' : ''}`}
        aria-label="工作台导航"
      >
        <a
          href="#"
          className="brand"
          onClick={(e) => {
            e.preventDefault();
            navigate('chat');
          }}
        >
          <span className="brand-mark">
            <Search size={18} />
          </span>
          <span>科研检索</span>
        </a>
        <button
          className="mobile-close icon-button"
          aria-label="收起导航"
          onClick={() => setSidebarOpen(false)}
        >
          <PanelLeftClose size={20} />
        </button>
        <div className="project-switch">
          <span className="sidebar-caption">当前课题</span>
          <div className="project-select-row">
            <select
              aria-label="选择课题"
              value={selected}
              onChange={(e) => {
                const nextProject = e.target.value;
                if (nextProject === selected) return;
                requestNavigation(() => {
                  setSelected(nextProject);
                  setSidebarOpen(false);
                });
              }}
            >
              <option value="">选择或创建课题</option>
              {projects.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.archived ? '已归档 · ' : ''}
                  {p.title}
                </option>
              ))}
            </select>
            <ChevronDown size={14} />
          </div>
          <button
            className="new-project"
            onClick={() =>
              requestNavigation(() => {
                setProjectModal('new');
              })
            }
          >
            <Plus size={14} />
            新建课题
          </button>
        </div>
        <nav aria-label="主要功能">
          {primaryNavigation.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${view === item.id ? 'active' : ''}`}
              aria-label={item.label}
              aria-current={view === item.id ? 'page' : undefined}
              onClick={() => navigate(item.id)}
            >
              <item.icon size={18} />
              <span>{item.label}</span>
            </button>
          ))}
        </nav>
        <details
          className="advanced-navigation"
          open={advancedOpen}
          onToggle={(event) => setAdvancedOpen(event.currentTarget.open)}
        >
          <summary>高级工具</summary>
          <p>调研、审阅与实验记录</p>
          <nav aria-label="高级工具">
            {advancedNavigation.map((item) => (
              <button
                key={item.id}
                className={`nav-item ${view === item.id ? 'active' : ''}`}
                aria-label={item.label}
                aria-current={view === item.id ? 'page' : undefined}
                onClick={() => navigate(item.id)}
              >
                <item.icon size={17} />
                <span>{item.label}</span>
                {item.id === 'evidence' && pendingClaims > 0 && (
                  <span className="nav-count">{pendingClaims}</span>
                )}
              </button>
            ))}
          </nav>
        </details>
        <div className="sidebar-bottom">
          <button
            className={`nav-item ${view === 'settings' ? 'active' : ''}`}
            onClick={() => navigate('settings')}
          >
            <Settings2 size={18} />
            设置与备份
          </button>
          <div className="local-status">
            <span className={`status-dot ${settings ? 'online' : ''}`} />
            {settings ? '本地工作空间' : '等待连接服务'}
          </div>
        </div>
      </aside>
      <div className={`main-shell ${view === 'chat' ? 'chat-shell' : ''}`}>
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="icon-button mobile-menu"
              aria-label="打开导航"
              aria-controls="workspace-navigation"
              aria-expanded={sidebarOpen}
              onClick={() => setSidebarOpen(true)}
            >
              <Menu size={20} />
            </button>
            <strong>{currentTitle}</strong>
          </div>
          {workspace && (
            <div className="topbar-project" title={workspace.project.title}>
              <BookOpen size={14} />
              <span>{workspace.project.title}</span>
            </div>
          )}
        </header>
        <main id="main-content" className={view === 'chat' ? 'chat-main' : undefined} tabIndex={-1}>
          {notice && (
            <div
              className={`notice ${notice.error ? 'error' : 'success'}`}
              role={notice.error ? 'alert' : 'status'}
            >
              {notice.error ? <AlertCircle size={18} /> : <CheckCircle2 size={18} />}
              <span>{notice.text}</span>
              <button className="icon-button" aria-label="关闭通知" onClick={() => setNotice(null)}>
                <X size={16} />
              </button>
            </div>
          )}
          {view !== 'settings' && settings && !settings.model_configured && (
            <div className="model-banner">
              <span className="model-banner-icon">
                <Sparkles size={17} />
              </span>
              <span>主模型尚未配置，资料导入和检索仍可使用；生成回答需要配置模型。</span>
              <button onClick={() => navigate('settings')}>
                查看设置 <ArrowRight size={14} />
              </button>
            </div>
          )}
          {view === 'settings' ? (
            <SettingsView
              settings={settings}
              workspace={workspace}
              busy={busy}
              perform={perform}
              bootstrap={bootstrap}
            />
          ) : loading || workspaceLoading ? (
            <div className="workspace-loading" role="status">
              <LoaderCircle className="spin" size={28} />
              <span>正在打开研究工作空间…</span>
            </div>
          ) : !props ? (
            <Welcome
              connected={Boolean(settings)}
              create={() => setProjectModal('new')}
              demo={() => setDemoConfirm(true)}
              retry={() => void bootstrap()}
            />
          ) : (
            <>
              {workspace?.project.title.includes('示例') && (
                <div className="demo-banner">
                  <FlaskConical size={15} />
                  教学示例工作区 · 演示材料不代表真实研究结论
                </div>
              )}
              {view === 'overview' && <Overview {...props} edit={() => setProjectModal('edit')} />}
              {view === 'documents' && <DocumentsView {...props} />}
              {view === 'compare' && <ComparisonView key={workspace?.project.id} {...props} />}
              {view === 'research' && <ResearchView {...props} />}
              {view === 'evidence' && <EvidenceView {...props} />}
              {view === 'memory' && <MemoryView {...props} />}
              {view === 'reports' && <ReportsView {...props} />}
              {view === 'experiments' && <ExperimentsView {...props} />}
              {view === 'chat' && (
                <div className="chat-content">
                  <ChatView key={workspace?.project.id} {...props} initialMode="retrieve" />
                </div>
              )}
            </>
          )}
        </main>
      </div>
      {projectModal && (
        <ProjectForm
          project={projectModal === 'edit' ? workspace?.project : undefined}
          busy={busy === 'project'}
          onClose={() => setProjectModal(null)}
          onSubmit={async (body) => {
            const ok = await perform(
              'project',
              async () => {
                const p = await api<Project>(
                  projectModal === 'edit' ? `/projects/${selected}` : '/projects',
                  { method: projectModal === 'edit' ? 'PATCH' : 'POST', body },
                );
                setProjects(await api<Project[]>('/projects'));
                setSelected(p.id);
                if (p.id === selectedRef.current) await refresh();
                if (projectModal === 'new') setView('documents');
              },
              projectModal === 'edit' ? '课题已更新' : '课题已创建',
            );
            if (ok) setProjectModal(null);
          }}
        />
      )}
      {demoConfirm && (
        <Modal
          title="载入教学示例"
          subtitle="单独创建一个带「示例」标签的课题，不会覆盖已有资料。"
          onClose={() => setDemoConfirm(false)}
        >
          <div className="modal-body">
            <p className="body-copy">
              示例包含预设资料、证据、记忆与报告，用于认识工作流程。所有演示结论都应视为教学内容。
            </p>
            <div className="form-actions">
              <Button variant="secondary" onClick={() => setDemoConfirm(false)}>
                返回
              </Button>
              <Button loading={busy === 'demo'} onClick={() => void loadDemo()}>
                <FlaskConical size={16} />
                确认载入示例
              </Button>
            </div>
          </div>
        </Modal>
      )}
      {documentSelection && (
        <DocumentReader selection={documentSelection} onClose={() => setDocumentSelection(null)} />
      )}
      {pendingNavigation && (
        <Modal title="报告还有未保存修改" onClose={() => setPendingNavigation(null)}>
          <div className="modal-body">
            <p className="body-copy">离开后，这些修改将被丢弃。可以留在当前报告，保存新版本后再继续。</p>
            <div className="form-actions">
              <Button variant="secondary" onClick={() => setPendingNavigation(null)}>
                继续编辑
              </Button>
              <Button
                variant="danger"
                onClick={() => {
                  const proceed = pendingNavigation;
                  setPendingNavigation(null);
                  proceed();
                }}
              >
                丢弃修改并继续
              </Button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  );
}

function Welcome({
  connected,
  create,
  demo,
  retry,
}: {
  connected: boolean;
  create: () => void;
  demo: () => void;
  retry: () => void;
}) {
  return (
    <div className="welcome">
      <h1>创建课题，开始检索</h1>
      <p>导入论文和文档，找到相关证据，再根据这批证据生成回答。</p>
      <div className="welcome-actions">
        <Button onClick={create} disabled={!connected}>
          <Plus size={17} />
          创建第一个课题
        </Button>
        <Button variant="secondary" onClick={demo} disabled={!connected}>
          <FlaskConical size={16} />
          载入教学示例
        </Button>
        {!connected && (
          <Button variant="secondary" onClick={retry}>
            <RefreshCw size={16} />
            重新连接
          </Button>
        )}
      </div>
      <div className="welcome-workflow">
        {[
          { n: '01', title: '建立资料库', text: '文档、论文与网页，集中整理。', icon: BookOpen },
          { n: '02', title: '查找证据', text: '查看相关片段与来源位置。', icon: Search },
          { n: '03', title: '回答与核对', text: '用本次结果回答，点开引用核对原文。', icon: FileCheck2 },
        ].map((x) => (
          <div key={x.n}>
            <span className="step-number">{x.n}</span>
            <x.icon size={22} />
            <h3>{x.title}</h3>
            <p>{x.text}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

function Overview({
  workspace: w,
  settings,
  navigate,
  openDocument,
  edit,
}: ViewProps & { edit: () => void }) {
  const active = w.runs.find((r) => ['queued', 'running', 'paused'].includes(r.status));
  const reviewed = w.claims.filter((c) => c.reviewed_by === 'human').length;
  const stats = [
    {
      title: '研究资料',
      value: w.documents.length,
      unit: '篇',
      icon: BookOpen,
      view: 'documents' as View,
      caption: '已保存资料',
    },
    {
      title: '证据主张',
      value: w.claims.length,
      unit: '条',
      icon: FileCheck2,
      view: 'evidence' as View,
      caption: `${reviewed} 条已人工审阅`,
    },
    {
      title: '有效记忆',
      value: w.memories.filter((m) => m.status === 'active').length,
      unit: '条',
      icon: Layers3,
      view: 'memory' as View,
      caption: '后续调研参考',
    },
    {
      title: '报告版本',
      value: w.reports.length,
      unit: '版',
      icon: FileText,
      view: 'reports' as View,
      caption: '查看版本记录',
    },
  ];
  return (
    <>
      <SectionTitle
        title="课题概览"
        description="检索原文、运行调研，并核对生成内容。"
        actions={
          <Button variant="secondary" onClick={edit}>
            编辑课题
          </Button>
        }
      />
      <section className="panel project-summary">
        <div>
          <h2>{w.project.title}</h2>
          <p>{w.project.question}</p>
        </div>
        <div className="workspace-primary-actions">
          <Button onClick={() => navigate('chat')}>
            <Search size={16} />
            打开检索问答
          </Button>
          <Button variant="secondary" onClick={() => navigate('research')}>
            <Workflow size={16} />
            {active ? '查看进行中的调研' : '规划新一轮调研'}
          </Button>
        </div>
        <p className="workspace-purpose">
          检索问答：查找资料，基于本次证据回答并核对原文。高级工具中保留调研任务与历史产出。
        </p>
      </section>
      <div className="workspace-summary" aria-label="课题记录统计">
        {stats.map((s) => (
          <button key={s.title} onClick={() => navigate(s.view)} title={s.caption}>
            <s.icon size={15} />
            <span>{s.title}</span>
            <strong>{s.value}</strong>
            <span>{s.unit}</span>
          </button>
        ))}
      </div>
      <div className="overview-grid">
        <section className="panel">
          <div className="panel-heading">
            <h2>
              <BookOpen size={18} />
              最近资料
            </h2>
            <button className="text-button" onClick={() => navigate('documents')}>
              查看资料库
              <ArrowRight size={14} />
            </button>
          </div>
          {w.documents.length ? (
            <div className="document-list compact">
              {w.documents
                .slice(-4)
                .reverse()
                .map((d) => (
                  <button className="document-row" key={d.id} onClick={() => openDocument(d.id)}>
                    <span className={`file-icon ${d.kind}`}>
                      <FileText size={20} />
                    </span>
                    <span className="row-main">
                      <strong>{d.title}</strong>
                      <small>
                        {d.authors?.length ? d.authors.slice(0, 2).join('、') : '本地研究资料'} ·{' '}
                        {d.year || formatDate(d.created_at)}
                      </small>
                    </span>
                    <Badge>{d.kind === 'abstract' ? '摘要' : d.kind.toUpperCase()}</Badge>
                  </button>
                ))}
            </div>
          ) : (
            <EmptyState
              icon={<BookOpen size={28} />}
              title="尚未导入资料"
              description="导入论文、文档或网页，为课题建立可靠的上下文。"
              action={
                <Button variant="secondary" onClick={() => navigate('documents')}>
                  <Plus size={16} />
                  添加资料
                </Button>
              }
            />
          )}
        </section>
        <section className="panel next-panel">
          <div className="panel-heading">
            <h2>
              <Workflow size={18} />
              Agent 调研
            </h2>
            <Badge tone={active ? 'green' : 'neutral'}>{active ? '任务进行中' : '准备就绪'}</Badge>
          </div>
          <div className="next-content">
            <h3>
              {active ? '当前任务进行中' : w.documents.length ? '基于资料规划、补检和核验' : '先导入研究资料'}
            </h3>
            <p>
              {active
                ? `当前阶段：${active.stage || '准备中'}。任务进度会自动更新。`
                : w.documents.length
                  ? '模型提出研究计划、缺口和查询；程序按去重、次数与调用预算决定是否补检，再核验并生成报告。'
                  : '上传论文或保存文本后，可以使用本地检索和调研任务。'}
            </p>
            <Button
              variant="secondary"
              onClick={() => navigate(w.documents.length ? 'research' : 'documents')}
            >
              {w.documents.length ? '打开调研任务' : '整理课题资料'}
              <ArrowRight size={15} />
            </Button>
            {!settings?.model_configured && <small className="muted">调研任务需要先配置主模型。</small>}
          </div>
        </section>
      </div>
      <details className="panel scope-details">
        <summary>研究范围与约束</summary>
        <p>
          {w.project.scope ||
            '尚未定义研究范围。补充研究对象、时间范围与排除条件，可以帮助后续调研保持聚焦。'}
        </p>
        <button className="text-button" onClick={edit}>
          完善范围
          <ArrowRight size={15} />
        </button>
      </details>
    </>
  );
}

function ProjectForm({
  project,
  busy,
  onClose,
  onSubmit,
}: {
  project?: Project;
  busy: boolean;
  onClose: () => void;
  onSubmit: (body: { title: string; question: string; scope: string }) => Promise<void>;
}) {
  const [title, setTitle] = useState(project?.title || '');
  const [question, setQuestion] = useState(project?.question || '');
  const [scope, setScope] = useState(project?.scope || '');
  return (
    <Modal
      title={project ? '编辑课题' : '创建研究课题'}
      subtitle="一个清晰的问题，是研究最好的起点。"
      onClose={onClose}
    >
      <form
        className="modal-body form-stack"
        onSubmit={(e) => {
          e.preventDefault();
          void onSubmit({ title: title.trim(), question: question.trim(), scope: scope.trim() });
        }}
      >
        <Field label="课题名称">
          <input
            autoFocus
            required
            maxLength={160}
            value={title}
            onChange={(e) => setTitle(e.target.value)}
            placeholder="例如：小模型的工具调用能力研究"
          />
        </Field>
        <Field label="核心研究问题">
          <textarea
            required
            rows={4}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="你希望通过这项研究回答什么？"
          />
        </Field>
        <Field label="研究范围（可选）" hint="可以描述研究对象、时间范围、对比基线与排除条件。">
          <textarea
            rows={3}
            value={scope}
            onChange={(e) => setScope(e.target.value)}
            placeholder="例如：关注开源模型，在同一任务集上比较…"
          />
        </Field>
        <div className="form-actions">
          <Button variant="secondary" onClick={onClose}>
            取消
          </Button>
          <Button type="submit" disabled={!title.trim() || !question.trim()} loading={busy}>
            {project ? '保存课题' : '创建课题'}
          </Button>
        </div>
      </form>
    </Modal>
  );
}

function DocumentReader({
  selection: { document: doc, quote, locator, span },
  onClose,
}: {
  selection: DocumentSelection;
  onClose: () => void;
}) {
  const mark = useRef<HTMLElement>(null);
  const { index, warning } = locateEvidence(doc.content, quote || '', locator, span);
  useEffect(() => {
    const timer = setTimeout(
      () => mark.current?.scrollIntoView({ behavior: 'smooth', block: 'center' }),
      150,
    );
    return () => clearTimeout(timer);
  }, []);
  return (
    <Modal
      wide
      title={doc.title}
      subtitle={`${doc.kind === 'abstract' ? '论文摘要 · 不代表已读取全文' : doc.kind.toUpperCase()} · ${doc.content.length.toLocaleString()} 字符 · ${formatDate(doc.created_at)}`}
      onClose={onClose}
    >
      <div className="reader-meta">
        <span>
          {doc.authors?.join('、') || '未标注作者'}
          {doc.year ? ` · ${doc.year}` : ''}
        </span>
        {safeUrl(doc.url) && (
          <a className="text-button" href={safeUrl(doc.url)} target="_blank" rel="noopener noreferrer">
            打开来源
            <ExternalLink size={14} />
          </a>
        )}
      </div>
      {quote && (
        <div className="quote-location">
          <Search size={15} />
          <span>
            证据定位：{locator || '已保存原文'}
            {warning && ` · ${warning}`}
          </span>
        </div>
      )}
      {quote && index < 0 && <blockquote className="quote-fallback">{quote}</blockquote>}
      <article className="document-content">
        {index >= 0 && quote ? (
          <>
            {doc.content.slice(0, index)}
            <mark ref={mark}>{quote}</mark>
            {doc.content.slice(index + quote.length)}
          </>
        ) : (
          doc.content
        )}
      </article>
    </Modal>
  );
}

function SettingsView({
  settings,
  workspace,
  busy,
  perform,
  bootstrap,
}: {
  settings: Settings | null;
  workspace: Workspace | null;
  busy: string;
  perform: ViewProps['perform'];
  bootstrap: () => Promise<void>;
}) {
  const [token, setToken] = useState(() => sessionStorage.getItem(TOKEN_KEY) || '');
  const [checkingModel, setCheckingModel] = useState(false);
  const [modelCheck, setModelCheck] = useState('');
  const checkModel = async () => {
    if (checkingModel) return;
    setCheckingModel(true);
    setModelCheck('');
    try {
      const result = await api<{
        status: 'ok';
        model_calls: number;
        reported_tokens: number;
        elapsed_ms: number;
      }>('/settings/model-check', { method: 'POST' });
      setModelCheck(
        `连接成功 · ${result.model_calls} 次请求 · 服务报告 ${result.reported_tokens} tokens · ${result.elapsed_ms} ms。此结果不评价回答质量。`,
      );
    } catch (error) {
      setModelCheck(error instanceof Error ? error.message : '连接检测未完成，请检查服务配置。');
    } finally {
      setCheckingModel(false);
    }
  };
  return (
    <>
      <SectionTitle
        eyebrow="WORKSPACE PREFERENCES"
        title="设置与备份"
        description="查看服务能力，管理连接，并为研究资料保留一份副本。"
        actions={
          <Button variant="secondary" onClick={() => void bootstrap()}>
            <RefreshCw size={15} />
            刷新状态
          </Button>
        }
      />
      <div className="settings-grid">
        <section className="panel">
          <div className="panel-heading">
            <h2>
              <Sparkles size={18} />
              模型与检索
            </h2>
            <Badge tone={settings?.model_configured ? 'green' : 'amber'}>
              {settings?.model_configured ? '主模型已配置' : '主模型未配置'}
            </Badge>
          </div>
          <div className="settings-body">
            <dl className="settings-list">
              <div>
                <dt>主模型</dt>
                <dd>{settings?.model_name || '未配置'}</dd>
              </div>
              <div>
                <dt>模型服务</dt>
                <dd>{settings?.model_base_url || '未配置'}</dd>
              </div>
              <div>
                <dt>论文检索</dt>
                <dd>
                  {settings?.search_provider || '以服务端配置为准'}{' '}
                  <Badge tone={settings?.search_configured ? 'green' : 'neutral'}>
                    {settings?.search_configured ? '已配置' : '未配置'}
                  </Badge>
                </dd>
              </div>
              <div>
                <dt>语义检索</dt>
                <dd>{settings?.capabilities?.semantic_search ? '已配置' : '未配置 · 可使用基础检索'}</dd>
              </div>
              {settings?.embedding_model && (
                <div>
                  <dt>向量模型</dt>
                  <dd>{settings.embedding_model}</dd>
                </div>
              )}
              <div>
                <dt>轻量特征排序器</dt>
                <dd>
                  {settings?.ranker_error
                    ? settings.ranker_error
                    : settings?.ranker_loaded
                      ? '已加载训练权重'
                      : '基础排序器'}
                </dd>
              </div>
              <div>
                <dt>文字 CrossEncoder 重排</dt>
                <dd>
                  {settings?.cross_encoder_configured
                    ? settings.cross_encoder_remote
                      ? '远程服务已配置'
                      : '本地模型已配置'
                    : '未配置'}
                </dd>
              </div>
              <div>
                <dt>多模态重排</dt>
                <dd>
                  {settings?.multimodal_reranker_configured
                    ? settings.multimodal_reranker_remote
                      ? '远程服务已配置'
                      : '本地模型已配置'
                    : '未配置'}
                </dd>
              </div>
            </dl>
            {settings?.embedding_note && <p className="muted small">{settings.embedding_note}</p>}
            <div className="info-box">
              <CircleHelp size={17} />
              <p>
                模型凭据由本地后端的环境配置管理，网页不会读取或展示密钥。“已配置”不代表连接测试成功，服务可用性以实际请求结果为准。更新配置后重启后端，再刷新状态。未配置主模型时，可以继续整理资料、研究记忆与实验记录。
              </p>
            </div>
            <div className="form-stack">
              <Button
                variant="secondary"
                disabled={!settings?.model_configured}
                loading={checkingModel}
                onClick={() => void checkModel()}
              >
                测试模型连接
              </Button>
              <p className="muted small">发送固定测试内容，不发送课题资料；最多调用两次，可能产生费用。</p>
              {modelCheck && (
                <p role="status" className="small">
                  {modelCheck}
                </p>
              )}
            </div>
            {settings?.capabilities && (
              <details className="capabilities">
                <summary>查看当前服务能力</summary>
                <pre>{JSON.stringify(settings.capabilities, null, 2)}</pre>
              </details>
            )}
          </div>
        </section>
        <section className="panel">
          <div className="panel-heading">
            <h2>
              <Settings2 size={18} />
              本地访问连接
            </h2>
          </div>
          <form
            className="settings-body form-stack"
            onSubmit={(e) => {
              e.preventDefault();
              if (token.trim()) sessionStorage.setItem(TOKEN_KEY, token.trim());
              else sessionStorage.removeItem(TOKEN_KEY);
              void bootstrap();
            }}
          >
            <Field
              label="本地访问令牌"
              hint="仅当后端启用访问保护时填写。这不是模型 API Key；只保存在当前浏览器会话。"
            >
              <input
                type="password"
                autoComplete="off"
                value={token}
                onChange={(e) => setToken(e.target.value)}
                placeholder="未启用访问保护时留空"
              />
            </Field>
            <Button type="submit" variant="secondary">
              保存连接
            </Button>
            <p className="muted small">
              后端默认监听本机地址。模型问答和调研会向已配置的模型服务发送必要的研究上下文。
            </p>
          </form>
        </section>
        <section className="panel">
          <div className="panel-heading">
            <h2>
              <Database size={18} />
              课题备份
            </h2>
          </div>
          <div className="settings-body">
            <p className="body-copy">
              导出当前课题的结构化 JSON 备份，保留资料、证据、记忆、报告和研究记录；完整备份包含已保存的 PDF
              原件。
            </p>
            <div className="backup-target">
              <span className="file-icon">
                <Database size={20} />
              </span>
              <div>
                <strong>{workspace?.project.title || '尚未选择课题'}</strong>
                <small>课题完整备份 · JSON</small>
              </div>
            </div>
            <Button
              disabled={!workspace}
              loading={busy === 'backup'}
              onClick={() =>
                workspace &&
                void perform(
                  'backup',
                  () =>
                    download(
                      `/projects/${workspace.project.id}/export`,
                      `${workspace.project.title}-备份.json`,
                    ),
                  '备份已开始下载',
                )
              }
            >
              <ArrowDownToLine size={16} />
              下载课题备份
            </Button>
            <Button
              variant="secondary"
              disabled={!workspace}
              loading={busy === 'text-backup'}
              onClick={() =>
                workspace &&
                void perform(
                  'text-backup',
                  () =>
                    download(
                      `/projects/${workspace.project.id}/export?include_pdf=false`,
                      `${workspace.project.title}-文字记录.json`,
                    ),
                  '文字记录已开始下载',
                )
              }
            >
              仅导出文字记录（不含 PDF 原件）
            </Button>
          </div>
        </section>
        <section className="panel">
          <div className="panel-heading">
            <h2>
              <Leaf size={18} />
              使用这间研究室
            </h2>
          </div>
          <div className="settings-body guide-list">
            <p>
              <strong>01 · 先收集，再推论</strong>
              <span>导入正文或论文摘要，为每条结论保留可追溯来源。</span>
            </p>
            <p>
              <strong>02 · 主张需要审阅</strong>
              <span>模型核验是辅助判断。打开证据原文，标注你自己的审阅意见。</span>
            </p>
            <p>
              <strong>03 · 记忆持续更新</strong>
              <span>将确认的发现和决策保存为记忆；修改会保留审计记录。</span>
            </p>
          </div>
        </section>
      </div>
    </>
  );
}
