import { useEffect, useRef, useState } from 'react';
import { api, download, imageObjectUrl } from './api';
import { Button, SectionTitle } from './components';
import type { ViewProps } from './context';

type Mode = 'hybrid' | 'visual' | 'lexical' | 'colsmol';
interface IndexedDocument {
  document_id: string;
  title: string;
  pages: number;
  indexed_pages: number;
  late_indexed_pages?: number | null;
}
interface Status {
  configured: boolean;
  model: string | null;
  colsmol_configured?: boolean;
  colsmol_loaded?: boolean;
  documents: IndexedDocument[];
}
interface PageResult {
  id: string;
  document_id: string;
  page_number: number;
  title: string;
  text: string;
  locator: string;
  score: number;
  ranks: Record<string, number | null>;
  channel_scores?: Record<string, number | null>;
}
interface SearchResponse {
  results: PageResult[];
  trace: { page_count: number; indexed_pages: number; channels: string[]; warnings: string[] };
}
const rankLabels: Record<string, string> = {
  lexical: '页面文字',
  text_to_image: '文字找图',
  image_to_image: '以图找图',
  colsmol: '文档多向量',
};

export function PagePreview({
  projectId,
  result,
  expectedPdfSha256,
  expectedImageSha256,
}: {
  projectId: string;
  result: Pick<PageResult, 'document_id' | 'page_number' | 'title'>;
  expectedPdfSha256?: string;
  expectedImageSha256?: string;
}) {
  const [image, setImage] = useState('');
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    let url = '';
    const params = new URLSearchParams();
    if (expectedPdfSha256) params.set('pdf_sha256', expectedPdfSha256);
    if (expectedImageSha256) params.set('image_sha256', expectedImageSha256);
    const query = params.toString();
    void imageObjectUrl(
      `/projects/${projectId}/documents/${result.document_id}/pages/${result.page_number}/image${query ? `?${query}` : ''}`,
      controller.signal,
    )
      .then((value) => {
        if (controller.signal.aborted) URL.revokeObjectURL(value);
        else {
          url = value;
          setImage(value);
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setFailed(true);
      });
    return () => {
      controller.abort();
      if (url) URL.revokeObjectURL(url);
    };
  }, [projectId, result.document_id, result.page_number, expectedPdfSha256, expectedImageSha256]);
  if (failed) return <p className="small muted">原页预览加载失败，资料可能已变化。</p>;
  if (!image) return <p className="small muted">正在加载原页…</p>;
  return (
    <a
      href={image}
      target="_blank"
      rel="noreferrer"
      aria-label={`放大查看${result.title}第 ${result.page_number} 页`}
    >
      <img
        className="multimodal-preview"
        src={image}
        alt={`${result.title}第 ${result.page_number} 页原图`}
      />
    </a>
  );
}

export function imageBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    if (file.size > 4 * 1024 * 1024) {
      reject(new Error('检索图片不能超过 4 MB。'));
      return;
    }
    const reader = new FileReader();
    reader.onerror = () => reject(new Error('图片读取失败。'));
    reader.onload = () => {
      if (typeof reader.result !== 'string' || !reader.result.includes(','))
        reject(new Error('图片读取失败。'));
      else resolve(reader.result.slice(reader.result.indexOf(',') + 1));
    };
    reader.readAsDataURL(file);
  });
}

export function MultimodalView({
  workspace,
  perform,
  onBack,
}: Pick<ViewProps, 'workspace' | 'perform'> & { onBack: () => void }) {
  const [status, setStatus] = useState<Status | null>(null);
  const [statusError, setStatusError] = useState('');
  const [query, setQuery] = useState('');
  const [image, setImage] = useState<File | null>(null);
  const [mode, setMode] = useState<Mode>('lexical');
  const [documentId, setDocumentId] = useState('');
  const [response, setResponse] = useState<SearchResponse | null>(null);
  const [working, setWorking] = useState('');
  const workingRef = useRef(false);
  const prefix = `/projects/${workspace.project.id}/multimodal`;

  async function loadStatus(signal?: AbortSignal) {
    try {
      const value = await api<Status>(`${prefix}/status`, { signal });
      if (signal?.aborted) return;
      setStatus(value);
      setStatusError('');
    } catch (error) {
      if (signal?.aborted) return;
      setStatusError(error instanceof Error ? error.message : '多模态状态读取失败。');
    }
  }
  useEffect(() => {
    const controller = new AbortController();
    setStatus(null);
    setResponse(null);
    setDocumentId('');
    void loadStatus(controller.signal);
    return () => controller.abort();
    // A project change remounts/reloads this view; do not reload on form changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prefix]);

  async function index(doc: IndexedDocument, advanced = false) {
    if (workingRef.current) return;
    workingRef.current = true;
    setWorking(`${advanced ? 'late:' : ''}${doc.document_id}`);
    try {
      const ok = await perform(
        'multimodal-index',
        async () => {
          await api(`${prefix}/${advanced ? 'colsmol/' : ''}index/${doc.document_id}`, { method: 'POST' });
          await loadStatus();
        },
        '视觉索引已建立',
      );
      if (!ok) await loadStatus();
    } finally {
      workingRef.current = false;
      setWorking('');
    }
  }
  async function search() {
    if (workingRef.current) return;
    workingRef.current = true;
    setWorking('search');
    setResponse(null);
    try {
      await perform('multimodal-search', async () => {
        const value = await api<SearchResponse>(`${prefix}/retrieve`, {
          method: 'POST',
          body: {
            query: query.trim(),
            mode,
            limit: 8,
            ...(image ? { image_base64: await imageBase64(image) } : {}),
            ...(documentId ? { document_ids: [documentId] } : {}),
          },
        });
        setResponse(value);
      });
    } finally {
      workingRef.current = false;
      setWorking('');
    }
  }

  async function downloadOriginal(doc: IndexedDocument) {
    await perform('download-pdf', () =>
      download(`/projects/${workspace.project.id}/documents/${doc.document_id}/original`, `${doc.title}.pdf`),
    );
  }

  return (
    <>
      <SectionTitle
        title="论文图文检索"
        eyebrow="MULTIMODAL RETRIEVAL"
        description="查找论文原页，查看图表及其来源。"
      />
      <Button variant="secondary" onClick={onBack}>
        返回文字检索
      </Button>
      <section className="panel multimodal-panel">
        <h2>1. 准备论文页面</h2>
        <p className="small muted">
          新上传的 PDF 会保存原页。旧资料如果没有原件，请重新上传；扫描页不会自动生成文字。
        </p>
        {statusError && <p role="alert">{statusError}</p>}
        {!status && !statusError && <p role="status">正在检查视觉模型和资料…</p>}
        {status && !status.configured && (
          <p>视觉模型未启用。可以选择页面文字检索；图像检索请使用多模态启动方式。</p>
        )}
        {status && !status.documents.length && <p>当前课题还没有保存过 PDF 原件。请先在资料库上传 PDF。</p>}
        {status?.documents.map((doc) => (
          <div className="multimodal-doc" key={doc.document_id}>
            <span>
              <strong>{doc.title}</strong>
              <br />
              <small>
                视觉索引 {doc.indexed_pages}/{doc.pages} 页
              </small>
              <br />
              <small>
                文档多向量索引{' '}
                {doc.late_indexed_pages == null ? '未检查' : `${doc.late_indexed_pages}/${doc.pages} 页`}
              </small>
            </span>
            <div className="multimodal-doc-actions">
              <Button variant="secondary" onClick={() => void downloadOriginal(doc)}>
                下载原件
              </Button>
              <Button
                variant="secondary"
                disabled={!status.configured || Boolean(working)}
                onClick={() => void index(doc)}
              >
                {working === doc.document_id
                  ? '正在建立索引…'
                  : doc.indexed_pages === doc.pages
                    ? '检查索引'
                    : '建立或继续索引'}
              </Button>
              <Button
                variant="secondary"
                disabled={!status.colsmol_configured || Boolean(working)}
                onClick={() => void index(doc, true)}
              >
                {working === `late:${doc.document_id}` ? '正在建立多向量索引…' : '建立或检查多向量索引'}
              </Button>
            </div>
          </div>
        ))}
        <h2>2. 查找相关页面</h2>
        <div className="multimodal-form">
          <label>
            检索问题
            <textarea
              value={query}
              maxLength={3000}
              disabled={Boolean(working)}
              onChange={(e) => {
                setQuery(e.target.value);
                setResponse(null);
              }}
              placeholder="例如：寻找模型结构图或实验结果曲线"
            />
          </label>
          <label>
            检索方式
            <select
              value={mode}
              disabled={Boolean(working)}
              onChange={(e) => {
                const value = e.target.value as Mode;
                setMode(value);
                setResponse(null);
                if (value === 'lexical' || value === 'colsmol') setImage(null);
              }}
            >
              <option value="hybrid">图文融合（实验）</option>
              <option value="visual">仅视觉相似度</option>
              <option value="colsmol">文档多向量检索</option>
              <option value="lexical">仅页面文字（默认）</option>
            </select>
          </label>
          {mode === 'hybrid' && (
            <p className="small muted">图文等权融合在现有公开数据实验中未优于文字检索，请对照原页使用。</p>
          )}
          <label>
            资料范围
            <select
              disabled={Boolean(working)}
              value={documentId}
              onChange={(e) => {
                setDocumentId(e.target.value);
                setResponse(null);
              }}
            >
              <option value="">当前课题的全部 PDF</option>
              {status?.documents.map((doc) => (
                <option key={doc.document_id} value={doc.document_id}>
                  {doc.title}
                </option>
              ))}
            </select>
          </label>
          {mode === 'colsmol' && (
            <p className="small muted">
              先为资料建立多向量索引；模型主要使用英文训练，中文效果尚未验证。结果需回到原页核对。
            </p>
          )}
          {import.meta.env.VITE_IMAGE_QUERY === '1' && mode !== 'lexical' && mode !== 'colsmol' && (
            <label>
              可选：上传一张图片寻找相似页面
              <input
                type="file"
                disabled={Boolean(working)}
                accept="image/png,image/jpeg,image/webp"
                onChange={(e) => {
                  setImage(e.target.files?.[0] || null);
                  setResponse(null);
                }}
              />
            </label>
          )}
          <Button
            disabled={
              Boolean(working) ||
              (!query.trim() && !image) ||
              (mode === 'colsmol' ? !status?.colsmol_configured : mode !== 'lexical' && !status?.configured)
            }
            onClick={() => void search()}
          >
            {working === 'search' ? '正在检索…' : '检索论文页面'}
          </Button>
        </div>
        {response && (
          <div aria-live="polite" className="multimodal-results">
            <p>
              共 {response.trace.page_count} 页；本次参与视觉召回 {response.trace.indexed_pages} 页。
            </p>
            {response.trace.warnings.map((warning) => (
              <p className="small muted" key={warning}>
                {warning}
              </p>
            ))}
            {!response.results.length && <p>没有找到匹配的页面。</p>}
            {response.results.map((result, index) => (
              <article key={result.id} className="multimodal-result">
                <div>
                  <strong>
                    {index + 1}. {result.title} · {result.locator}
                  </strong>
                  <p className="small muted">
                    {Object.entries(result.ranks)
                      .map(([channel, rank]) => `${rankLabels[channel] || channel}：${rank ?? '未召回'}`)
                      .join(' · ')}
                  </p>
                  <details className="small muted">
                    <summary>查看排序分数</summary>
                    <p>本次排序：{result.score.toFixed(4)}。分数仅用于同次查询排序，不代表答案正确概率。</p>
                    {Object.entries(result.channel_scores || {}).map(([channel, value]) => (
                      <p key={channel}>
                        {rankLabels[channel] || channel}：{value == null ? '未召回' : value.toFixed(4)}
                      </p>
                    ))}
                  </details>
                  <p className="small">{result.text || '该页未提取出文字，请查看原页。'}</p>
                </div>
                <PagePreview projectId={workspace.project.id} result={result} />
              </article>
            ))}
          </div>
        )}
      </section>
    </>
  );
}
