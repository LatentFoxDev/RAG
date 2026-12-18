import { ArrowUpRight, ChevronDown } from 'lucide-react';
import { Modal } from './components';
import type { ViewProps } from './context';
import { PagePreview } from './MultimodalView';
import type { AnswerSource, Evidence, PageTextEvidence, RetrievalAnswer, VisualReference } from './types';

interface CommonResult {
  id: string;
  document_id: string;
  title: string;
  text: string;
  locator: string;
  quote: string | null;
  chunk_locator: string | null;
  chunk_id?: string;
  section_path?: string[];
  matched_sentence?: string;
  ranks: Record<string, number>;
  retrieval_rank?: number;
  rerank_score?: number;
}

export type Result =
  | (CommonResult & { kind: 'page'; page_number: number; text_evidence?: PageTextEvidence[] })
  | (CommonResult & { kind: 'chunk' });

export type PreviewPage = Pick<VisualReference, 'document_id' | 'page_number' | 'title'> &
  Partial<Pick<VisualReference, 'pdf_sha256' | 'image_sha256'>>;

export function OriginalPageDialog({
  projectId,
  page,
  onClose,
}: {
  projectId: string;
  page: PreviewPage;
  onClose: () => void;
}) {
  return (
    <Modal wide title={page.title} subtitle={`第 ${page.page_number} 页 · PDF 原页`} onClose={onClose}>
      <div className="qa-page-dialog">
        <PagePreview
          projectId={projectId}
          result={page}
          expectedPdfSha256={page.pdf_sha256}
          expectedImageSha256={page.image_sha256}
        />
      </div>
    </Modal>
  );
}

interface EvidenceItem {
  key: string;
  result?: Result;
  source?: AnswerSource;
  citation?: Evidence;
  reference?: VisualReference;
}

const rankLabels: Record<string, string> = {
  text: '文字检索',
  visual: '论文图文检索',
  image: '图片相似检索',
};

function mergeEvidence(results: Result[], answer: RetrievalAnswer | null) {
  const items: EvidenceItem[] = results.map((result) => ({ key: result.id, result }));
  for (const source of answer?.used_sources ?? []) {
    const matches = items.filter(({ result }) => {
      if (!result || result.document_id !== source.document_id) return false;
      if (result.kind === 'page') {
        return source.kind !== 'chunk' && result.page_number === source.page_number;
      }
      return (
        source.kind === 'chunk' &&
        (source.chunk_id
          ? result.chunk_id === source.chunk_id || result.id === `chunk:${source.chunk_id}`
          : result.locator === source.locator &&
            (result.quote === source.text || result.text === source.text))
      );
    });
    if (matches.length === 1 && !matches[0].source) matches[0].source = source;
    else items.push({ key: `source:${source.source_id}`, source });
  }
  for (const [index, citation] of (answer?.citations ?? []).entries()) {
    const matches = items.filter(
      ({ source, result }) =>
        (source?.document_id ?? result?.document_id) === citation.document_id &&
        (citation.source_id && source
          ? source.source_id === citation.source_id
          : Boolean(citation.chunk_id && result?.kind === 'chunk' && result.chunk_id === citation.chunk_id)),
    );
    if (matches.length === 1 && !matches[0].citation) matches[0].citation = citation;
    else items.push({ key: `citation:${index}`, citation });
  }
  for (const reference of answer?.visual_references ?? []) {
    const match = items.find(({ source, result }) =>
      source
        ? source.source_id === reference.source_id &&
          source.document_id === reference.document_id &&
          source.page_number === reference.page_number
        : result?.kind === 'page' &&
          result.document_id === reference.document_id &&
          result.page_number === reference.page_number,
    );
    if (match) match.reference = reference;
    else items.push({ key: `reference:${reference.source_id}`, reference });
  }
  return items;
}

export function RetrievalEvidence({
  results,
  answer,
  workspace,
  openDocument,
  openPage,
}: Pick<ViewProps, 'workspace' | 'openDocument'> & {
  results: Result[];
  answer: RetrievalAnswer | null;
  openPage: (page: PreviewPage) => void;
}) {
  const items = mergeEvidence(results, answer);
  return (
    <details className="qa-evidence-list">
      <summary>
        查看 {items.length} 条证据
        <ChevronDown size={15} />
      </summary>
      <div className="qa-evidence-items">
        {items.map(({ key, result, source, citation, reference }) => {
          const documentId =
            source?.document_id ?? result?.document_id ?? reference?.document_id ?? citation?.document_id;
          const title =
            source?.title ??
            result?.title ??
            reference?.title ??
            workspace.documents.find((document) => document.id === documentId)?.title ??
            '来源资料';
          const locator = source?.locator ?? result?.locator ?? reference?.locator ?? citation?.locator;
          const sourceId = source?.source_id ?? reference?.source_id ?? citation?.source_id;
          const pageNumber =
            reference?.page_number ??
            source?.page_number ??
            (result?.kind === 'page' ? result.page_number : undefined);
          const excerpts =
            source?.text_evidence ?? (result?.kind === 'page' ? result.text_evidence : undefined);
          const quote = citation?.quote || result?.quote || (source?.kind === 'chunk' ? source.text : '');
          const previewText =
            source?.text || result?.matched_sentence || result?.text || citation?.quote || result?.quote;
          const headings = source?.section_path ?? result?.section_path;
          return (
            <article className="qa-evidence-item" key={key}>
              <div className="qa-evidence-meta">
                {sourceId && <span>[{sourceId}]</span>}
                <small>{locator}</small>
                {source && <span className="qa-evidence-tag">已提供给模型</span>}
                {(citation || reference) && <span className="qa-evidence-tag cited">已引用</span>}
              </div>
              <h3>{title}</h3>
              {!!headings?.length && <p className="qa-detail-note">{headings.join(' › ')}</p>}
              {previewText && <p className="qa-excerpt">{previewText}</p>}
              {!!excerpts?.length && (!!source || excerpts.length > 1) && (
                <details>
                  <summary>查看 {excerpts.length} 段命中文字</summary>
                  {excerpts.map((excerpt) => (
                    <div key={excerpt.chunk_id}>
                      {!!excerpt.section_path?.length && (
                        <p className="qa-detail-note">{excerpt.section_path.join(' › ')}</p>
                      )}
                      {excerpt.quote !== previewText && <p className="qa-excerpt">{excerpt.quote}</p>}
                      <button
                        type="button"
                        className="qa-text-link"
                        onClick={() => documentId && openDocument(documentId, excerpt.quote, excerpt.locator)}
                      >
                        查看原文 · {excerpt.locator}
                        <ArrowUpRight size={13} />
                      </button>
                    </div>
                  ))}
                </details>
              )}
              <div className="qa-evidence-actions">
                {documentId && quote && (citation || (excerpts?.length ?? 0) <= 1) && (
                  <button
                    type="button"
                    className="qa-text-link"
                    onClick={() => {
                      if (citation) openDocument(documentId, quote, citation.locator, citation.chunk_span);
                      else openDocument(documentId, quote, result?.chunk_locator || locator);
                    }}
                  >
                    查看文字原文
                    <ArrowUpRight size={13} />
                  </button>
                )}
                {documentId && pageNumber != null && (
                  <button
                    type="button"
                    className="qa-text-link"
                    onClick={() =>
                      openPage({
                        document_id: documentId,
                        page_number: pageNumber,
                        title,
                        pdf_sha256: reference?.pdf_sha256 ?? source?.pdf_sha256,
                        image_sha256: reference?.image_sha256 ?? source?.image_sha256,
                      })
                    }
                  >
                    查看论文原页
                    <ArrowUpRight size={13} />
                  </button>
                )}
                {result && (
                  <details>
                    <summary>查看命中来源</summary>
                    {result.retrieval_rank != null && (
                      <p>
                        重排前融合排名：第 {result.retrieval_rank} 名
                        {result.rerank_score != null && `；重排分数：${result.rerank_score.toFixed(3)}`}。
                      </p>
                    )}
                    <p>
                      {Object.entries(result.ranks)
                        .map(([channel, rank]) => `${rankLabels[channel] || channel}：第 ${rank} 名`)
                        .join('；')}
                    </p>
                  </details>
                )}
              </div>
            </article>
          );
        })}
      </div>
    </details>
  );
}
