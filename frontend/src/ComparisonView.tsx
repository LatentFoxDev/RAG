import { useState } from 'react';
import { ArrowRight, FileText, History, Table2 } from 'lucide-react';
import { api, formatDate } from './api';
import { Badge, Button, EmptyState, Field, SectionTitle } from './components';
import type { ViewProps } from './context';
import type { Comparison, ComparisonField, Evidence } from './types';

const fields: { id: ComparisonField; label: string }[] = [
  { id: 'research_question', label: '研究问题' },
  { id: 'method', label: '方法' },
  { id: 'datasets', label: '数据集' },
  { id: 'experimental_setup', label: '实验设置' },
  { id: 'metrics', label: '指标与结果' },
  { id: 'limitations', label: '局限' },
];
const fieldLabel = (id: ComparisonField) => fields.find((field) => field.id === id)?.label || id;

export function ComparisonView({
  workspace: w,
  settings,
  busy,
  perform,
  refresh,
  openDocument,
  navigate,
}: ViewProps) {
  const [documentIds, setDocumentIds] = useState<string[]>([]);
  const [selectedFields, setSelectedFields] = useState<ComparisonField[]>(
    fields.slice(1).map((field) => field.id),
  );
  const [question, setQuestion] = useState('');
  const [selected, setSelected] = useState<Comparison | null>(null);
  const history = w.comparisons || [];
  const result = selected || history[history.length - 1];
  const working = busy === 'compare';

  async function compare() {
    if (
      busy ||
      !settings?.model_configured ||
      documentIds.length < 2 ||
      documentIds.length > 5 ||
      !selectedFields.length
    )
      return;
    await perform(
      'compare',
      async () => {
        const comparison = await api<Comparison>(`/projects/${w.project.id}/compare`, {
          method: 'POST',
          body: { document_ids: documentIds, fields: selectedFields, question: question.trim() },
        });
        setSelected(comparison);
        await refresh();
      },
      '论文比较已保存。请逐项核对引文与实验条件。',
    );
  }

  function citations(items: Evidence[], label: string) {
    return items.length > 0 ? (
      <div className="comparison-citations">
        {items.map((citation, index) => (
          <button
            type="button"
            key={`${citation.chunk_id || citation.document_id}-${index}`}
            aria-label={`${label} 查看引文 ${index + 1}`}
            disabled={!w.documents.some((doc) => doc.id === citation.document_id)}
            onClick={() =>
              openDocument(citation.document_id, citation.quote, citation.locator, citation.chunk_span)
            }
          >
            <FileText size={13} />
            <span>{citation.locator || '已保存原文'}</span>
            <ArrowRight size={13} />
          </button>
        ))}
      </div>
    ) : (
      <small className="muted">没有可定位引文</small>
    );
  }

  return (
    <>
      <SectionTitle
        eyebrow="COMPARE WITH CONTEXT"
        title="论文对比"
        description="在相同维度下阅读多篇资料，为每个比较单元保留出处和适用条件。"
      />
      <section className="panel comparison-form">
        <form
          onSubmit={(event) => {
            event.preventDefault();
            void compare();
          }}
        >
          <fieldset disabled={working}>
            <legend>选择 2–5 篇当前课题资料</legend>
            {w.documents.length ? (
              <div className="comparison-documents">
                {w.documents.map((doc) => (
                  <label className="comparison-document" key={doc.id}>
                    <input
                      type="checkbox"
                      aria-label={`选择资料 ${doc.title}`}
                      checked={documentIds.includes(doc.id)}
                      disabled={!documentIds.includes(doc.id) && documentIds.length >= 5}
                      onChange={(event) =>
                        setDocumentIds((current) =>
                          event.target.checked ? [...current, doc.id] : current.filter((id) => id !== doc.id),
                        )
                      }
                    />
                    <span>
                      <strong>{doc.title}</strong>
                      <small>{doc.kind === 'abstract' ? '仅摘要 · 不代表全文' : '已保存的资料文本'}</small>
                    </span>
                  </label>
                ))}
              </div>
            ) : (
              <p className="muted">当前还没有资料，请先在资料库导入论文。</p>
            )}
            <p className="small muted">
              已选 {documentIds.length} 篇。比较只使用已保存的文本，不会自动获取全文。
            </p>
          </fieldset>
          <fieldset disabled={working}>
            <legend>比较维度</legend>
            <div className="comparison-fields">
              {fields.map((field) => (
                <label key={field.id}>
                  <input
                    type="checkbox"
                    checked={selectedFields.includes(field.id)}
                    onChange={(event) =>
                      setSelectedFields((current) =>
                        event.target.checked
                          ? [...current, field.id]
                          : current.filter((id) => id !== field.id),
                      )
                    }
                  />
                  {field.label}
                </label>
              ))}
            </div>
          </fieldset>
          <Field label="比较关注点（可选）" hint="例如：这些方法是否在相同数据集与实验条件下评测？">
            <textarea
              aria-label="比较关注点（可选）"
              rows={2}
              value={question}
              maxLength={1000}
              disabled={working}
              onChange={(event) => setQuestion(event.target.value)}
            />
          </Field>
          <div className="comparison-actions">
            <Button
              type="submit"
              loading={working}
              disabled={
                !settings?.model_configured ||
                documentIds.length < 2 ||
                documentIds.length > 5 ||
                selectedFields.length === 0 ||
                Boolean(busy)
              }
            >
              <Table2 size={16} />
              生成并保存对比
            </Button>
            {!settings?.model_configured && (
              <Button variant="secondary" onClick={() => navigate('settings')}>
                查看模型设置
              </Button>
            )}
            <span className="small muted">调用已配置的主模型，会使用 API 额度。缺失信息不会自动补全。</span>
          </div>
        </form>
      </section>

      {history.length > 0 && (
        <section className="panel comparison-history" aria-label="已保存的论文比较">
          <h2>
            <History size={17} /> 比较记录
          </h2>
          <select
            aria-label="选择比较记录"
            value={result?.id || ''}
            onChange={(event) => setSelected(history.find((item) => item.id === event.target.value) || null)}
          >
            {[...history].reverse().map((item) => (
              <option key={item.id} value={item.id}>
                {formatDate(item.created_at, true)} ·{' '}
                {item.question || item.documents.map((doc) => doc.title).join(' / ')}
              </option>
            ))}
          </select>
        </section>
      )}

      {result ? (
        <section className="panel comparison-result" aria-label="论文比较结果">
          <div className="comparison-result-heading">
            <h2>{result.question || '已保存的多论文比较'}</h2>
            <p className="small muted">
              {formatDate(result.created_at, true)} · {result.usage.model_calls} 次模型调用 ·{' '}
              {result.usage.tokens_used} tokens
            </p>
            <p className="body-copy">
              以下为保存时的文本比较快照。引文可定位不等于结论已被证明；资料更新后请重新比较。片段未找到也不代表全文没有。
            </p>
          </div>
          {result.warnings.length > 0 && (
            <ul className="comparison-warnings">
              {result.warnings.map((warning, index) => (
                <li key={index}>{warning}</li>
              ))}
            </ul>
          )}
          <div
            className="comparison-table-scroll"
            tabIndex={0}
            role="region"
            aria-label="可横向滚动的论文对比表"
          >
            <table className="comparison-table">
              <caption>各篇资料的方法、实验条件和证据比较</caption>
              <thead>
                <tr>
                  <th scope="col">比较维度</th>
                  {result.documents.map((doc) => (
                    <th scope="col" key={doc.id}>
                      <strong>{doc.title}</strong>
                      <small>
                        {doc.kind === 'abstract' ? '仅摘要' : doc.source_scope || '已保存文本'} ·{' '}
                        {doc.provided_chunks}/{doc.total_chunks} 个片段
                      </small>
                      {doc.truncated && <Badge tone="amber">仅提供部分片段</Badge>}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {result.fields.map((field) => (
                  <tr key={field}>
                    <th scope="row">{fieldLabel(field)}</th>
                    {result.documents.map((doc) => {
                      const cell = result.cells.find(
                        (item) => item.document_id === doc.id && item.field === field,
                      );
                      const reported = cell?.status === 'reported' && cell.citations.length > 0;
                      return (
                        <td key={doc.id}>
                          <Badge tone={reported ? 'green' : 'amber'}>
                            {reported
                              ? '有引文 · 待核对'
                              : cell?.status === 'not_found'
                                ? '片段未找到'
                                : '证据不足'}
                          </Badge>
                          <p>
                            {reported
                              ? cell.value
                              : cell?.status === 'not_found'
                                ? '提供的片段中未找到该项信息。'
                                : '现有证据不足，暂不展示推测结论。'}
                          </p>
                          {cell?.conditions && (
                            <p className="comparison-condition">
                              <strong>适用条件：</strong>
                              {cell.conditions}
                            </p>
                          )}
                          {cell?.reason && <small className="muted">{cell.reason}</small>}
                          {citations(cell?.citations || [], `${doc.title} ${fieldLabel(field)}`)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {result.differences.length > 0 && (
            <div className="comparison-differences">
              <h3>差异与可比条件</h3>
              <p className="small muted">这些是基于片段的模型判断，不是自动性能排名。</p>
              {result.differences.map((difference, index) => (
                <article key={`${difference.field}-${index}`}>
                  <Badge tone="amber">
                    {difference.status === 'model_assessed' && difference.citations.length
                      ? '模型判断 · 待复核'
                      : '证据不足'}
                  </Badge>
                  <h4>{fieldLabel(difference.field)}</h4>
                  <p>
                    {difference.status === 'model_assessed' && difference.citations.length
                      ? difference.summary
                      : '现有证据不足以作出可靠差异判断。'}
                  </p>
                  {difference.conditions && (
                    <p className="comparison-condition">比较条件：{difference.conditions}</p>
                  )}
                  {citations(difference.citations, `${fieldLabel(difference.field)} 差异`)}
                </article>
              ))}
            </div>
          )}
        </section>
      ) : (
        <div className="panel">
          <EmptyState
            icon={<Table2 size={32} />}
            title="让论文之间的差异有据可查"
            description="选择至少两篇资料后生成比较。没有模型配置时，仍可浏览已有比较记录。"
          />
        </div>
      )}
    </>
  );
}
