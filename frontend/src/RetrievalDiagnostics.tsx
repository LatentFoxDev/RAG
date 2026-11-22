import { Field } from './components';
import type { Document, RetrievedChunk, RetrievalMode, RetrievalTrace } from './types';

export interface RetrievalOptions {
  mode: RetrievalMode;
  limit: number;
  documentIds: string[];
  yearFrom: string;
  yearTo: string;
}
export interface DiagnosticSnapshot {
  trace: RetrievalTrace;
  query: string;
  documentTitles: string[];
  options: RetrievalOptions;
}
const modeLabels: Record<RetrievalMode, string> = {
  bm25: 'BM25 关键词检索',
  vector: '向量语义检索',
  rrf: 'RRF 融合检索',
};
export function validateRetrievalOptions(options: RetrievalOptions): string {
  for (const year of [options.yearFrom, options.yearTo]) {
    if (year && (!/^\d{4}$/.test(year) || Number(year) < 1500 || Number(year) > 2200))
      return '年份请填写 1500–2200 之间的整数，或留空。';
  }
  if (options.yearFrom && options.yearTo && Number(options.yearFrom) > Number(options.yearTo))
    return '起始年份不能晚于截止年份。';
  return '';
}
export function formatRetrievalScore(value: number | null | undefined): string {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(4) : '—';
}
export function RetrievalDiagnosticControls({
  enabled,
  onToggle,
  value,
  onChange,
  documents,
  disabled,
  embeddingConfigured,
}: {
  enabled: boolean;
  onToggle: (enabled: boolean) => void;
  value: RetrievalOptions;
  onChange: (options: RetrievalOptions) => void;
  documents: Document[];
  disabled: boolean;
  embeddingConfigured: boolean;
}) {
  const error = validateRetrievalOptions(value);
  return (
    <section className="retrieval-diagnostics-controls" aria-label="检索诊断设置">
      <label className="diagnostic-toggle">
        <input
          type="checkbox"
          checked={enabled}
          disabled={disabled}
          onChange={(event) => onToggle(event.target.checked)}
        />
        检索诊断
      </label>
      {!enabled ? (
        <p className="small muted">
          沿用课题当前检索配置；开启诊断可比较关键词、向量与融合排名，并限制资料范围。
        </p>
      ) : (
        <>
          <div className="diagnostic-options-grid">
            <Field label="检索方式">
              <select
                aria-label="检索方式"
                value={value.mode}
                disabled={disabled}
                onChange={(event) => onChange({ ...value, mode: event.target.value as RetrievalMode })}
              >
                {Object.entries(modeLabels).map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="返回片段数">
              <select
                aria-label="返回片段数"
                value={value.limit}
                disabled={disabled}
                onChange={(event) => onChange({ ...value, limit: Number(event.target.value) })}
              >
                {Array.from({ length: 20 }, (_, index) => index + 1).map((count) => (
                  <option key={count} value={count}>
                    {count}
                  </option>
                ))}
              </select>
            </Field>
            <Field label="起始年份">
              <input
                type="number"
                min={1500}
                max={2200}
                step={1}
                value={value.yearFrom}
                disabled={disabled}
                placeholder="不限"
                onChange={(event) => onChange({ ...value, yearFrom: event.target.value })}
              />
            </Field>
            <Field label="截止年份">
              <input
                type="number"
                min={1500}
                max={2200}
                step={1}
                value={value.yearTo}
                disabled={disabled}
                placeholder="不限"
                onChange={(event) => onChange({ ...value, yearTo: event.target.value })}
              />
            </Field>
          </div>
          <p className="small muted">年份包含起止边界；限制年份时，没有年份的资料可能被排除。</p>
          <details className="diagnostic-document-filter">
            <summary>
              文献范围：{value.documentIds.length ? `已选 ${value.documentIds.length} 篇` : '全部课题资料'}
            </summary>
            <p className="small muted">不勾选时使用全部资料；勾选后只检索选中的文献。</p>
            <div>
              {documents.map((doc) => (
                <label key={doc.id}>
                  <input
                    type="checkbox"
                    aria-label={`检索文献 ${doc.title}`}
                    checked={value.documentIds.includes(doc.id)}
                    disabled={
                      disabled || (!value.documentIds.includes(doc.id) && value.documentIds.length >= 100)
                    }
                    onChange={(event) =>
                      onChange({
                        ...value,
                        documentIds: event.target.checked
                          ? [...value.documentIds, doc.id]
                          : value.documentIds.filter((id) => id !== doc.id),
                      })
                    }
                  />
                  <span>
                    {doc.title}
                    <small>
                      {doc.year ?? '年份未知'}
                      {doc.kind === 'abstract' ? ' · 仅摘要' : ''}
                    </small>
                  </span>
                </label>
              ))}
              {!documents.length && <p className="small muted">还没有课题资料，请先导入原文。</p>}
            </div>
          </details>
          {!embeddingConfigured && (
            <p className="diagnostic-warning">
              Embedding 尚未配置，BM25 可直接使用；向量与 RRF 请求会明确报错，不会自动改用其他方法。
            </p>
          )}
          {error && (
            <p className="diagnostic-error" role="alert">
              {error}
            </p>
          )}
        </>
      )}
    </section>
  );
}

export function RetrievalTraceSummary({
  snapshot,
  resultCount,
}: {
  snapshot: DiagnosticSnapshot;
  resultCount: number;
}) {
  const { trace, query, options, documentTitles } = snapshot;
  return (
    <section className="retrieval-trace" aria-label="本次检索诊断">
      <h3>{modeLabels[trace.mode]} · 本次执行记录</h3>
      <p className="diagnostic-query">查询：{query}</p>
      <p className="small muted">
        范围：{documentTitles.length ? documentTitles.join('、') : '全部课题资料'}；年份：
        {options.yearFrom || '不限'} 至 {options.yearTo || '不限'}；返回上限：{options.limit}
      </p>
      <dl className="diagnostic-counters">
        <div>
          <dt>文献数量</dt>
          <dd>{trace.document_count}</dd>
        </div>
        <div>
          <dt>资料片段</dt>
          <dd>{trace.corpus_chunks}</dd>
        </div>
        <div>
          <dt>候选片段</dt>
          <dd>{trace.candidate_count}</dd>
        </div>
        <div>
          <dt>返回片段</dt>
          <dd>{resultCount}</dd>
        </div>
        <div>
          <dt>耗时</dt>
          <dd>{trace.elapsed_ms.toFixed(1)} ms</dd>
        </div>
      </dl>
      {trace.warnings.length > 0 && (
        <ul className="diagnostic-warning" aria-label="检索警告">
          {trace.warnings.map((warning, index) => (
            <li key={index}>{warning}</li>
          ))}
        </ul>
      )}
      <p className="small muted">
        显示的是上次执行的参数；修改筛选后需重新检索。各路分数不能跨量纲比较，也不能证明片段支持结论。候选数是召回候选的并集数量。
      </p>
    </section>
  );
}

export function RetrievalRanks({ result, mode }: { result: RetrievedChunk; mode: RetrievalMode }) {
  const rank = (value: number | null | undefined, participates: boolean) =>
    !participates ? '未参与' : value == null ? '未进入候选' : `第 ${value} 名`;
  return (
    <dl className="retrieval-ranks" aria-label="各路排名与分数">
      <div>
        <dt>BM25 排名</dt>
        <dd>{rank(result.bm25_rank, true)}</dd>
        <dt>BM25 分数</dt>
        <dd>{formatRetrievalScore(result.bm25_score)}</dd>
      </div>
      <div>
        <dt>向量排名</dt>
        <dd>{rank(result.semantic_rank, mode !== 'bm25')}</dd>
        <dt>向量分数</dt>
        <dd>{formatRetrievalScore(result.semantic_score)}</dd>
      </div>
      <div>
        <dt>{mode === 'rrf' ? 'RRF 融合分数' : 'RRF 参考分数（未用于最终排序）'}</dt>
        <dd>{formatRetrievalScore(result.fusion_score)}</dd>
      </div>
    </dl>
  );
}
