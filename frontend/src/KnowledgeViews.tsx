import { useState } from 'react';
import {
  ArrowRight,
  BookOpen,
  Check,
  CheckCircle2,
  ChevronDown,
  Clock3,
  ExternalLink,
  FileCheck2,
  FilePlus2,
  FileText,
  Filter,
  History,
  Layers3,
  Link,
  Pencil,
  Plus,
  Quote,
  Search,
  Trash2,
  Upload,
  X,
} from 'lucide-react';
import { api, formatDate, safeUrl, upload } from './api';
import { Badge, Button, EmptyState, Field, Modal, SectionTitle } from './components';
import type { ViewProps } from './context';
import type { Audit, ClaimReviewContext, ClaimStatus, Document, Memory, MemoryKind, Paper } from './types';
import { EvidenceAuditPanel } from './EvidenceAuditPanel';

const kinds: Record<string, string> = {
  pdf: 'PDF',
  docx: 'Word',
  web: '网页',
  abstract: '论文摘要',
  text: '文本',
};
export const claimLabels: Record<ClaimStatus, string> = {
  supported: '证据支持',
  partial: '部分支持',
  contradicted: '存在反证',
  insufficient: '证据不足',
  unreviewed: '待核验',
};
const claimTones: Record<ClaimStatus, string> = {
  supported: 'green',
  partial: 'amber',
  contradicted: 'red',
  insufficient: 'amber',
  unreviewed: 'neutral',
};
const memoryLabels: Record<MemoryKind, string> = {
  context: '研究背景',
  decision: '研究决策',
  finding: '研究发现',
  question: '待解问题',
};

export function DocumentsView(props: ViewProps) {
  const { workspace: w, openDocument } = props;
  const [query, setQuery] = useState('');
  const [kind, setKind] = useState('all');
  const [importMode, setImportMode] = useState<'file' | 'text' | 'url' | 'search' | null>(null);
  const docs = w.documents.filter(
    (d) =>
      (kind === 'all' || d.kind === kind) &&
      `${d.title} ${d.authors?.join(' ')} ${d.content}`
        .toLocaleLowerCase()
        .includes(query.toLocaleLowerCase()),
  );
  return (
    <>
      <SectionTitle
        eyebrow="YOUR KNOWLEDGE COLLECTION"
        title="资料库"
        description="将原始资料保存在这里，作为每一次研究判断的起点。"
        actions={
          <>
            <Button variant="secondary" onClick={() => setImportMode('search')}>
              <Search size={16} />
              检索论文
            </Button>
            <Button onClick={() => setImportMode('file')}>
              <Plus size={16} />
              导入资料
            </Button>
          </>
        }
      />
      <div className="library-banner">
        <div className="library-symbol">
          <BookOpen size={28} />
        </div>
        <div>
          <h3>已保存的研究资料</h3>
          <p>支持 PDF、Word、文本和网页。检索保存的论文会明确标注为摘要。</p>
        </div>
        <span className="library-count">
          {w.documents.length}
          <small>份研究资料</small>
        </span>
      </div>
      <section className="panel">
        <div className="toolbar">
          <div className="search-input">
            <Search size={17} />
            <input
              aria-label="筛选资料"
              placeholder="搜索标题、作者或正文…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {query && (
              <button aria-label="清除搜索" onClick={() => setQuery('')}>
                <X size={15} />
              </button>
            )}
          </div>
          <label className="filter-select">
            <Filter size={15} />
            <select aria-label="资料类型" value={kind} onChange={(e) => setKind(e.target.value)}>
              <option value="all">全部类型</option>
              {Object.entries(kinds).map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
            <ChevronDown size={13} />
          </label>
          <span className="count-label">{docs.length} 份资料</span>
        </div>
        {docs.length ? (
          <div className="document-list">
            {[...docs].reverse().map((doc) => (
              <button className="document-row" key={doc.id} onClick={() => openDocument(doc.id)}>
                <span className={`file-icon ${doc.kind}`}>
                  <FileText size={22} />
                </span>
                <span className="row-main">
                  <strong>{doc.title}</strong>
                  <small>
                    {doc.authors?.length ? doc.authors.slice(0, 3).join('、') : '未标注作者'}
                    {doc.year ? ` · ${doc.year}` : ''}
                    <span className="row-description">{doc.content.replace(/\s+/g, ' ').slice(0, 110)}</span>
                  </small>
                </span>
                <span className="row-end">
                  <Badge tone={doc.kind === 'abstract' ? 'amber' : 'neutral'}>
                    {kinds[doc.kind] || doc.kind}
                  </Badge>
                  <small>{formatDate(doc.created_at)}</small>
                </span>
                <ArrowRight className="row-arrow" size={16} />
              </button>
            ))}
          </div>
        ) : (
          <EmptyState
            icon={<BookOpen size={30} />}
            title={query || kind !== 'all' ? '没有匹配的资料' : '建立你的第一份研究资料'}
            description={
              query || kind !== 'all'
                ? '试试其他关键词，或调整资料类型。'
                : '上传论文、导入网页，或直接粘贴研究笔记。资料会持久保存在当前课题中。'
            }
            action={
              !query && kind === 'all' ? (
                <Button variant="secondary" onClick={() => setImportMode('text')}>
                  <FilePlus2 size={16} />
                  粘贴一段文本
                </Button>
              ) : undefined
            }
          />
        )}
      </section>
      {importMode && <ImportModal {...props} initialMode={importMode} onClose={() => setImportMode(null)} />}
    </>
  );
}

function ImportModal({
  workspace: w,
  busy,
  perform,
  refresh,
  initialMode,
  onClose,
}: ViewProps & { initialMode: 'file' | 'text' | 'url' | 'search'; onClose: () => void }) {
  const [mode, setMode] = useState(initialMode);
  const [title, setTitle] = useState('');
  const [content, setContent] = useState('');
  const [url, setUrl] = useState('');
  const [file, setFile] = useState<File | null>(null);
  const [search, setSearch] = useState(w.project.question);
  const [results, setResults] = useState<Paper[] | null>(null);
  const [provider, setProvider] = useState('');
  const [saved, setSaved] = useState<Set<string>>(new Set());
  const prefix = `/projects/${w.project.id}`;
  async function submit() {
    const ok = await perform(
      'import',
      async () => {
        if (mode === 'file') {
          if (!file) throw new Error('请先选择要上传的文件。');
          await upload<Document>(`${prefix}/documents/upload`, file);
        }
        if (mode === 'text')
          await api(`${prefix}/documents`, {
            method: 'POST',
            body: { title: title.trim(), content: content.trim(), kind: 'text' },
          });
        if (mode === 'url')
          await api(`${prefix}/documents/import`, { method: 'POST', body: { url: url.trim() } });
        await refresh();
      },
      '资料已保存到当前课题',
    );
    if (ok) onClose();
  }
  return (
    <Modal
      wide={mode === 'search'}
      title="为研究补充一份资料"
      subtitle="保留原始来源，让后续结论能够回到证据。"
      onClose={onClose}
    >
      <div className="import-tabs" role="tablist" aria-label="导入方式">
        {[
          { id: 'file', label: '文件上传', icon: Upload },
          { id: 'text', label: '粘贴文本', icon: FileText },
          { id: 'url', label: '网页链接', icon: Link },
          { id: 'search', label: '论文检索', icon: Search },
        ].map((t) => (
          <button
            key={t.id}
            role="tab"
            aria-selected={mode === t.id}
            className={mode === t.id ? 'selected' : ''}
            onClick={() => setMode(t.id as typeof mode)}
          >
            <t.icon size={16} />
            {t.label}
          </button>
        ))}
      </div>
      {mode === 'search' ? (
        <div className="modal-body">
          <form
            className="paper-search"
            onSubmit={(e) => {
              e.preventDefault();
              void perform('paper-search', async () => {
                const response = await api<{ results: Paper[]; provider: string }>(`${prefix}/search`, {
                  method: 'POST',
                  body: { query: search.trim(), limit: 8 },
                });
                setResults(response.results);
                setProvider(response.provider);
              });
            }}
          >
            <input
              aria-label="论文搜索关键词"
              required
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="研究主题、论文标题或关键词"
            />
            <Button type="submit" loading={busy === 'paper-search'} disabled={!search.trim()}>
              <Search size={16} />
              搜索
            </Button>
          </form>
          <p className="small muted">搜索公开论文元数据。保存的是可获取的摘要，不代表已经阅读论文全文。</p>
          {results === null ? (
            <EmptyState
              icon={<Search size={28} />}
              title="寻找与问题相关的论文"
              description="输入研究关键词，检索结果将显示作者、年份和摘要。"
            />
          ) : results.length === 0 ? (
            <EmptyState
              icon={<Search size={28} />}
              title="本次未找到论文"
              description="尝试缩短关键词或使用英文主题词。"
            />
          ) : (
            <>
              <div className="search-result-meta">
                检索来源：{provider || '服务端论文检索'} · {results.length} 个结果
              </div>
              <div className="paper-results">
                {results.map((paper, i) => {
                  const key = paper.url || `${paper.title}-${i}`;
                  return (
                    <article className="paper-card" key={key}>
                      <div className="paper-top">
                        <Badge tone="amber">摘要</Badge>
                        <small>{paper.year || '年份未标注'}</small>
                      </div>
                      <h3>{paper.title}</h3>
                      <p className="paper-authors">{paper.authors?.join('、') || '作者未标注'}</p>
                      <p className="paper-abstract">
                        {paper.abstract || '当前来源未提供摘要，可打开原始来源查看。'}
                      </p>
                      <div className="paper-footer">
                        {safeUrl(paper.url) ? (
                          <a
                            className="text-button"
                            href={safeUrl(paper.url)}
                            target="_blank"
                            rel="noopener noreferrer"
                          >
                            原始来源
                            <ExternalLink size={13} />
                          </a>
                        ) : (
                          <span />
                        )}
                        <Button
                          variant="secondary"
                          disabled={saved.has(key) || !paper.abstract}
                          loading={busy === `paper-${i}`}
                          onClick={() =>
                            void perform(
                              `paper-${i}`,
                              async () => {
                                await api(`${prefix}/documents`, {
                                  method: 'POST',
                                  body: {
                                    title: paper.title,
                                    content: paper.abstract,
                                    url: paper.url,
                                    authors: paper.authors,
                                    year: paper.year ?? undefined,
                                    kind: 'abstract',
                                  },
                                });
                                setSaved((prev) => new Set([...prev, key]));
                                await refresh();
                              },
                              '论文摘要已保存',
                            )
                          }
                        >
                          {saved.has(key) ? (
                            <>
                              <Check size={14} />
                              已保存
                            </>
                          ) : (
                            <>
                              <Plus size={14} />
                              保存摘要
                            </>
                          )}
                        </Button>
                      </div>
                    </article>
                  );
                })}
              </div>
            </>
          )}
        </div>
      ) : (
        <form
          className="modal-body form-stack"
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          {mode === 'file' && (
            <>
              <label className={`upload-zone ${file ? 'has-file' : ''}`}>
                <input
                  aria-label="上传研究资料"
                  type="file"
                  accept=".pdf,.docx,.txt,.md,.markdown"
                  onChange={(e) => setFile(e.target.files?.[0] || null)}
                />
                <span className="upload-icon">
                  <Upload size={28} />
                </span>
                <strong>{file ? file.name : '点击选择研究文件'}</strong>
                <span>
                  {file ? `${(file.size / 1024).toFixed(1)} KB · 点击更换文件` : 'PDF、Word、TXT 或 Markdown'}
                </span>
                <small>文件将导入当前课题，由后端解析原文。</small>
              </label>
              <p className="small muted">扫描版 PDF 可能无法直接提取文字。导入后请打开资料检查解析结果。</p>
            </>
          )}
          {mode === 'text' && (
            <>
              <Field label="资料标题">
                <input
                  required
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="给这份笔记或摘录一个标题"
                />
              </Field>
              <Field label="原始文本">
                <textarea
                  required
                  rows={10}
                  value={content}
                  onChange={(e) => setContent(e.target.value)}
                  placeholder="粘贴正文、阅读笔记或研究背景…"
                />
              </Field>
            </>
          )}
          {mode === 'url' && (
            <>
              <Field label="网页地址">
                <input
                  type="url"
                  required
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://…"
                />
              </Field>
              <div className="info-box">
                <Link size={18} />
                <p>
                  导入公开网页的可读正文并保留来源地址。需要登录、无法访问或禁止抓取的页面可能无法导入，可改用文本或文件上传。
                </p>
              </div>
            </>
          )}
          <div className="form-actions">
            <Button variant="secondary" onClick={onClose}>
              取消
            </Button>
            <Button
              type="submit"
              loading={busy === 'import'}
              disabled={
                mode === 'file' ? !file : mode === 'text' ? !title.trim() || !content.trim() : !url.trim()
              }
            >
              <Plus size={15} />
              保存到资料库
            </Button>
          </div>
        </form>
      )}
    </Modal>
  );
}

export function EvidenceView({ workspace: w, settings, busy, perform, refresh, openDocument }: ViewProps) {
  const [filter, setFilter] = useState('all');
  const [review, setReview] = useState<ClaimReviewContext | null>(null);
  const claims = w.claims.filter(
    (c) =>
      filter === 'all' ||
      (filter === 'human'
        ? c.reviewed_by === 'human'
        : filter === 'pending'
          ? c.reviewed_by !== 'human'
          : c.status === filter),
  );
  const humanCount = w.claims.filter((c) => c.reviewed_by === 'human').length;
  return (
    <>
      <SectionTitle
        eyebrow="EVIDENCE BEFORE CONCLUSIONS"
        title="证据审阅"
        description="逐条核对研究主张，区分证据支持、推断与仍待回答的问题。"
      />
      <div className="evidence-summary">
        <div>
          <span className="summary-icon">
            <FileCheck2 size={22} />
          </span>
          <strong>
            {humanCount}
            <small> / {w.claims.length} 条</small>
          </strong>
          <span>已人工审阅</span>
        </div>
        <p>模型的判定是辅助线索。点击引文查看保存的原文，再记录你的判断。</p>
      </div>
      <div className="pill-tabs" aria-label="筛选证据">
        {[
          { id: 'all', label: '全部主张' },
          { id: 'pending', label: '待人工审阅' },
          { id: 'human', label: '已审阅' },
          { id: 'insufficient', label: '证据不足' },
          { id: 'contradicted', label: '存在反证' },
        ].map((f) => (
          <button key={f.id} className={filter === f.id ? 'selected' : ''} onClick={() => setFilter(f.id)}>
            {f.label}
          </button>
        ))}
      </div>
      {claims.length ? (
        <div className="claim-list">
          {[...claims].reverse().map((claim, i) => (
            <article className="claim-card panel" key={claim.id}>
              <div className="claim-header">
                <span className="item-number">{String(i + 1).padStart(2, '0')}</span>
                <Badge tone={claimTones[claim.status]}>{claimLabels[claim.status]}</Badge>
                <span className="review-label">
                  {claim.reviewed_by === 'human' ? (
                    <>
                      <CheckCircle2 size={14} />
                      人工审阅
                    </>
                  ) : claim.reviewed_by === 'model' ? (
                    '模型初审'
                  ) : (
                    '尚未审阅'
                  )}
                </span>
              </div>
              <h3>{claim.text}</h3>
              {claim.reason && <p className="claim-reason">{claim.reason}</p>}
              <div className="evidence-quotes">
                {claim.evidence.length ? (
                  claim.evidence.map((e, j) => {
                    const doc = w.documents.find((d) => d.id === e.document_id);
                    return (
                      <button
                        key={`${e.document_id}-${j}`}
                        className="evidence-quote"
                        onClick={() => openDocument(e.document_id, e.quote, e.locator, e.chunk_span)}
                      >
                        <Quote size={17} />
                        <span>
                          <q>{e.quote}</q>
                          <small>
                            <FileText size={12} />
                            {doc?.title || '来源资料'}
                            <span>· {e.locator || '原文片段'}</span>
                          </small>
                        </span>
                        <ArrowRight size={16} />
                      </button>
                    );
                  })
                ) : (
                  <div className="no-evidence">
                    <FileText size={16} />
                    暂无可追溯的引文，不能据此认定结论已被证实。
                  </div>
                )}
              </div>
              <EvidenceAuditPanel
                claim={claim}
                projectId={w.project.id}
                configured={Boolean(settings?.model_configured)}
                busy={busy}
                perform={perform}
                openDocument={openDocument}
              />
              <div className="claim-footer">
                <small>{formatDate(claim.created_at, true)}</small>
                <Button
                  variant="secondary"
                  loading={busy === `review-context-${claim.id}`}
                  disabled={Boolean(busy)}
                  onClick={() => {
                    void perform(`review-context-${claim.id}`, async () => {
                      setReview(
                        await api<ClaimReviewContext>(
                          `/projects/${w.project.id}/claims/${claim.id}/review-context`,
                        ),
                      );
                    });
                  }}
                >
                  <Pencil size={14} />
                  {claim.reviewed_by === 'human' ? '修改审阅' : '人工审阅'}
                </Button>
              </div>
            </article>
          ))}
        </div>
      ) : (
        <div className="panel">
          <EmptyState
            icon={<FileCheck2 size={32} />}
            title={w.claims.length ? '没有符合条件的主张' : '证据将在调研后汇集于此'}
            description="完成一次调研后，你可以在这里核对每条主张、查看原文，并保存人工审阅意见。"
          />
        </div>
      )}
      {review && (
        <ReviewForm
          context={review}
          loading={busy === 'review'}
          onClose={() => setReview(null)}
          onSubmit={async (status, reason) => {
            const ok = await perform(
              'review',
              async () => {
                await api(`/projects/${w.project.id}/claims/${review.claim.id}`, {
                  method: 'PATCH',
                  body: { status, reason, expected_review_token: review.review_token },
                });
                await refresh();
              },
              '审阅已保存，操作已记入审计记录',
            );
            if (ok) setReview(null);
          }}
        />
      )}
    </>
  );
}

function ReviewForm({
  context,
  loading,
  onClose,
  onSubmit,
}: {
  context: ClaimReviewContext;
  loading: boolean;
  onClose: () => void;
  onSubmit: (status: ClaimStatus, reason: string) => Promise<void>;
}) {
  const { claim, sources } = context;
  const [status, setStatus] = useState<Exclude<ClaimStatus, 'unreviewed'> | ''>(
    claim.reviewed_by === 'human' && claim.status !== 'unreviewed' ? claim.status : '',
  );
  const [reason, setReason] = useState(claim.reviewed_by === 'human' ? claim.reason || '' : '');
  const requiresEvidence = status === 'supported' || status === 'partial' || status === 'contradicted';
  const validEvidence =
    sources.length > 0 && sources.every((source) => source.available && source.citation_valid);
  const canSubmit = Boolean(status && reason.trim() && (!requiresEvidence || validEvidence));
  return (
    <Modal title="记录人工审阅" subtitle="你的判断将覆盖当前状态，并保留变更记录。" onClose={onClose}>
      <form
        className="modal-body form-stack"
        onSubmit={(e) => {
          e.preventDefault();
          if (status && canSubmit) void onSubmit(status, reason.trim());
        }}
      >
        <blockquote className="review-claim">{claim.text}</blockquote>
        {claim.reviewed_by === 'model' && (
          <p className="small muted">
            模型初审：{claimLabels[claim.status]}
            {claim.reason ? `；${claim.reason}` : ''}。请依据原文独立判断。
          </p>
        )}
        <div className="evidence-quotes">
          {sources.length ? (
            sources.map((source) => (
              <div className="review-source" key={source.evidence_index}>
                <p className="small muted">
                  {source.title || '来源资料'} · {source.source_scope} ·{' '}
                  {source.evidence.locator || '原文片段'}
                </p>
                <q>{source.evidence.quote}</q>
                {source.position_ambiguous && <p className="small muted">引文重复出现，请结合上下文核对。</p>}
                {source.available && source.citation_valid ? (
                  <details>
                    <summary>查看引用所在完整片段</summary>
                    <p className="review-source-context">{source.full_chunk_text}</p>
                  </details>
                ) : (
                  <p className="small muted">来源或引文当前无法验证，不能据此确认支持或反驳。</p>
                )}
              </div>
            ))
          ) : (
            <p className="small muted">没有可定位的引文，只能记录证据不足。</p>
          )}
        </div>
        <Field label="证据状态">
          <select
            required
            value={status}
            onChange={(e) => setStatus(e.target.value as Exclude<ClaimStatus, 'unreviewed'> | '')}
          >
            <option value="">请选择你的判断</option>
            {Object.entries(claimLabels)
              .filter(([value]) => value !== 'unreviewed')
              .map(([v, l]) => (
                <option key={v} value={v} disabled={!validEvidence && v !== 'insufficient'}>
                  {l}
                </option>
              ))}
          </select>
        </Field>
        <Field label="审阅理由">
          <textarea
            required
            rows={5}
            value={reason}
            onChange={(e) => setReason(e.target.value)}
            placeholder="原文支持了哪些部分？有哪些限制或反证？"
          />
        </Field>
        <div className="form-actions">
          <Button variant="secondary" onClick={onClose}>
            取消
          </Button>
          <Button type="submit" loading={loading} disabled={!canSubmit}>
            保存审阅
          </Button>
        </div>
      </form>
    </Modal>
  );
}

export function MemoryView(props: ViewProps) {
  const { workspace: w, busy, perform, refresh, openDocument } = props;
  const [filter, setFilter] = useState('active');
  const [editing, setEditing] = useState<Memory | 'new' | null>(null);
  const [remove, setRemove] = useState<Memory | null>(null);
  const [history, setHistory] = useState<{ memory: Memory; events: Audit[] } | null>(null);
  const memories = w.memories.filter((m) => filter === 'all' || m.status === filter);
  return (
    <>
      <SectionTitle
        eyebrow="KEEP YOUR RESEARCH IN CONTEXT"
        title="研究记忆"
        description="把背景、决策与发现沉淀下来，让下一轮研究从已有认识出发。"
        actions={
          <Button onClick={() => setEditing('new')}>
            <Plus size={16} />
            新增记忆
          </Button>
        }
      />
      <div className="memory-intro">
        <Layers3 size={23} />
        <p>
          <strong>记忆会延续，判断也可以改变。</strong> 新发现可先保留为待确认；修改与取代记录会留在历史中。
        </p>
      </div>
      <div className="toolbar bare">
        <div className="pill-tabs">
          {[
            { id: 'active', label: '有效记忆' },
            { id: 'proposed', label: '待确认' },
            { id: 'superseded', label: '已被取代' },
            { id: 'all', label: '全部' },
          ].map((f) => (
            <button key={f.id} className={filter === f.id ? 'selected' : ''} onClick={() => setFilter(f.id)}>
              {f.label}
              {f.id === 'proposed' && w.memories.some((m) => m.status === 'proposed') && (
                <span className="tab-count">{w.memories.filter((m) => m.status === 'proposed').length}</span>
              )}
            </button>
          ))}
        </div>
        <span className="count-label">{memories.length} 条记忆</span>
      </div>
      {memories.length ? (
        <div className="memory-grid">
          {[...memories].reverse().map((memory) => (
            <article className={`memory-card panel kind-${memory.kind}`} key={memory.id}>
              <div className="memory-header">
                <Badge
                  tone={
                    memory.kind === 'finding' ? 'green' : memory.kind === 'question' ? 'amber' : 'neutral'
                  }
                >
                  {memoryLabels[memory.kind]}
                </Badge>
                {memory.status !== 'active' && (
                  <Badge tone={memory.status === 'proposed' ? 'amber' : 'neutral'}>
                    {memory.status === 'proposed' ? '待确认' : '已被取代'}
                  </Badge>
                )}
                <div className="memory-tools">
                  <button
                    className="icon-button"
                    aria-label="查看记忆历史"
                    onClick={() =>
                      void perform('history', async () => {
                        const result = await api<{ events: Audit[] }>(`/projects/${w.project.id}/audit`);
                        setHistory({
                          memory,
                          events: result.events.filter((e) => e.entity_id === memory.id),
                        });
                      })
                    }
                  >
                    <History size={16} />
                  </button>
                  <button className="icon-button" aria-label="编辑记忆" onClick={() => setEditing(memory)}>
                    <Pencil size={15} />
                  </button>
                  <button className="icon-button" aria-label="删除记忆" onClick={() => setRemove(memory)}>
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>
              <p className="memory-content">{memory.content}</p>
              {Boolean(memory.conflicts?.length) && (
                <div className="memory-conflicts">
                  <strong>与已有记忆存在待核对之处</strong>
                  {memory.conflicts?.map((c, i) => (
                    <p key={i}>{c.reason}</p>
                  ))}
                </div>
              )}
              {memory.source_ids?.length > 0 && (
                <div className="memory-sources">
                  {memory.source_ids.map((id) => (
                    <button key={id} onClick={() => openDocument(id)}>
                      <FileText size={12} />
                      {w.documents.find((d) => d.id === id)?.title || '来源资料'}
                    </button>
                  ))}
                </div>
              )}
              <div className="memory-footer">
                <small>
                  <Clock3 size={12} />
                  {formatDate(memory.created_at, true)}
                </small>
                {memory.status === 'proposed' && (
                  <button
                    className="text-button"
                    disabled={busy === 'confirm-memory'}
                    onClick={() =>
                      void perform(
                        'confirm-memory',
                        async () => {
                          await api(`/projects/${w.project.id}/memories/${memory.id}`, {
                            method: 'PATCH',
                            body: { status: 'active' },
                          });
                          await refresh();
                        },
                        '记忆已确认',
                      )
                    }
                  >
                    <Check size={14} />
                    确认记忆
                  </button>
                )}
              </div>
            </article>
          ))}
        </div>
      ) : (
        <div className="panel">
          <EmptyState
            icon={<Layers3 size={30} />}
            title={
              filter === 'proposed'
                ? '暂时没有待确认的记忆'
                : filter === 'superseded'
                  ? '暂无被取代的记忆'
                  : '留住那些重要的研究判断'
            }
            description="记录课题背景、方法选择、阶段发现或待解问题。调研过程中产生的建议记忆也会出现在这里。"
            action={
              <Button variant="secondary" onClick={() => setEditing('new')}>
                <Plus size={15} />
                写下第一条记忆
              </Button>
            }
          />
        </div>
      )}
      {editing && (
        <MemoryForm
          {...props}
          memory={editing === 'new' ? undefined : editing}
          onClose={() => setEditing(null)}
        />
      )}
      {remove && (
        <Modal
          title="删除这条记忆？"
          subtitle="仅删除当前选中的记忆，审计记录仍会保留。"
          onClose={() => setRemove(null)}
        >
          <div className="modal-body">
            <blockquote className="review-claim">{remove.content}</blockquote>
            <div className="form-actions">
              <Button variant="secondary" onClick={() => setRemove(null)}>
                保留
              </Button>
              <Button
                variant="danger"
                loading={busy === 'delete-memory'}
                onClick={async () => {
                  const ok = await perform(
                    'delete-memory',
                    async () => {
                      await api(`/projects/${w.project.id}/memories/${remove.id}`, { method: 'DELETE' });
                      await refresh();
                    },
                    '记忆已删除',
                  );
                  if (ok) setRemove(null);
                }}
              >
                删除记忆
              </Button>
            </div>
          </div>
        </Modal>
      )}
      {history && (
        <Modal
          wide
          title="记忆版本与变更"
          subtitle="每次人工修改都会保留可追溯记录。"
          onClose={() => setHistory(null)}
        >
          <div className="modal-body">
            <div className="current-memory">
              <Badge tone="green">当前内容</Badge>
              <p>{history.memory.content}</p>
            </div>
            {history.events.length ? (
              <div className="audit-list">
                {[...history.events].reverse().map((event) => (
                  <div key={event.id} className="audit-item">
                    <div>
                      <History size={15} />
                      <strong>{event.action}</strong>
                      <small>{formatDate(event.created_at, true)}</small>
                    </div>
                    <details>
                      <summary>查看修改前后</summary>
                      <span className="small muted">修改前</span>
                      <pre>
                        {typeof event.before === 'string'
                          ? event.before
                          : JSON.stringify(event.before, null, 2)}
                      </pre>
                      <span className="small muted">修改后</span>
                      <pre>
                        {typeof event.after === 'string' ? event.after : JSON.stringify(event.after, null, 2)}
                      </pre>
                    </details>
                  </div>
                ))}
              </div>
            ) : (
              <p className="muted">这条记忆还没有可显示的变更记录。</p>
            )}
          </div>
        </Modal>
      )}
    </>
  );
}

function MemoryForm({
  workspace: w,
  busy,
  perform,
  refresh,
  memory,
  onClose,
}: ViewProps & { memory?: Memory; onClose: () => void }) {
  const [kind, setKind] = useState<MemoryKind>(memory?.kind || 'context');
  const [content, setContent] = useState(memory?.content || '');
  const [status, setStatus] = useState(memory?.status || 'active');
  const [sources, setSources] = useState<string[]>(memory?.source_ids || []);
  const [supersedes, setSupersedes] = useState('');
  return (
    <Modal
      title={memory ? '编辑研究记忆' : '新增研究记忆'}
      subtitle="写下简洁、明确、下一次仍然有用的信息。"
      onClose={onClose}
    >
      <form
        className="modal-body form-stack"
        onSubmit={async (e) => {
          e.preventDefault();
          const ok = await perform(
            'memory',
            async () => {
              if (memory)
                await api(`/projects/${w.project.id}/memories/${memory.id}`, {
                  method: 'PATCH',
                  body: { content: content.trim(), status },
                });
              else
                await api(`/projects/${w.project.id}/memories`, {
                  method: 'POST',
                  body: {
                    kind,
                    content: content.trim(),
                    source_ids: sources,
                    supersedes_id: supersedes || undefined,
                  },
                });
              await refresh();
            },
            '研究记忆已保存',
          );
          if (ok) onClose();
        }}
      >
        <div className="form-columns">
          <Field label="记忆类型">
            <select
              value={kind}
              disabled={Boolean(memory)}
              onChange={(e) => setKind(e.target.value as MemoryKind)}
            >
              {Object.entries(memoryLabels).map(([v, l]) => (
                <option key={v} value={v}>
                  {l}
                </option>
              ))}
            </select>
          </Field>
          {memory && (
            <Field label="记忆状态">
              <select value={status} onChange={(e) => setStatus(e.target.value as Memory['status'])}>
                <option value="active">有效</option>
                <option value="proposed">待确认</option>
                <option value="superseded">已被取代</option>
              </select>
            </Field>
          )}
        </div>
        <Field label="记忆内容">
          <textarea
            required
            rows={6}
            value={content}
            onChange={(e) => setContent(e.target.value)}
            placeholder="例如：本课题仅比较相同训练数据量下的方法表现…"
          />
        </Field>
        {!memory && (
          <>
            <Field label="取代已有记忆（可选）">
              <select value={supersedes} onChange={(e) => setSupersedes(e.target.value)}>
                <option value="">作为独立记忆保存</option>
                {w.memories
                  .filter((m) => m.status === 'active')
                  .map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.content.slice(0, 70)}
                    </option>
                  ))}
              </select>
            </Field>
            {w.documents.length > 0 && (
              <fieldset className="source-checkboxes">
                <legend>关联来源（可选）</legend>
                {w.documents.map((d) => (
                  <label key={d.id}>
                    <input
                      type="checkbox"
                      checked={sources.includes(d.id)}
                      onChange={(e) =>
                        setSources(
                          e.target.checked ? [...sources, d.id] : sources.filter((id) => id !== d.id),
                        )
                      }
                    />
                    <span>{d.title}</span>
                  </label>
                ))}
              </fieldset>
            )}
          </>
        )}
        <div className="form-actions">
          <Button variant="secondary" onClick={onClose}>
            取消
          </Button>
          <Button type="submit" loading={busy === 'memory'} disabled={!content.trim()}>
            保存记忆
          </Button>
        </div>
      </form>
    </Modal>
  );
}
