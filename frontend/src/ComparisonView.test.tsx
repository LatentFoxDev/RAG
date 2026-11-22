import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import App from './App';
import type { Comparison } from './types';
import { makeWorkspace, mockWorkspace, project, response, settings } from './test/workspaceFixtures';

function comparisonWorkspace() {
  const workspace = makeWorkspace();
  workspace.documents = [1, 2].map((index) => ({
    id: `doc-${index}`,
    project_id: project.id,
    title: `检索论文 ${index}`,
    url: '',
    authors: [],
    year: 2026,
    kind: index === 1 ? 'abstract' : 'pdf',
    content: `第 ${index} 篇论文说明：使用相同测试集比较检索方法。`,
    created_at: project.created_at,
    metadata: {},
  }));
  return workspace;
}
function comparisonResult(): Comparison {
  return {
    id: 'comparison-1',
    project_id: project.id,
    created_at: project.created_at,
    question: '比较检索方法',
    fields: ['method', 'datasets'],
    documents: [1, 2].map((index) => ({
      id: `doc-${index}`,
      title: `检索论文 ${index}`,
      kind: index === 1 ? 'abstract' : 'pdf',
      source_scope: index === 1 ? 'abstract' : 'full_text',
      sha256: 'test-hash',
      provided_chunks: 1,
      total_chunks: index,
      truncated: index === 2,
    })),
    cells: [
      {
        document_id: 'doc-1',
        field: 'method',
        value: '在统一测试集上比较方法',
        status: 'reported',
        conditions: '仅有摘要',
        reason: '可定位摘要原文',
        citations: [
          {
            document_id: 'doc-1',
            chunk_id: 'chunk-1',
            quote: '使用相同测试集比较检索方法。',
            locator: '段落 1',
          },
        ],
      },
      {
        document_id: 'doc-2',
        field: 'method',
        value: '不应显示的无引文结论',
        status: 'reported',
        conditions: '',
        reason: '缺少有效引文',
        citations: [],
      },
      {
        document_id: 'doc-1',
        field: 'datasets',
        value: '',
        status: 'not_found',
        conditions: '',
        reason: '提供的摘要没有数据集名称',
        citations: [],
      },
      {
        document_id: 'doc-2',
        field: 'datasets',
        value: '',
        status: 'insufficient',
        conditions: '',
        reason: '片段不足以判断',
        citations: [],
      },
    ],
    differences: [
      {
        field: 'method',
        summary: '不应显示的无证据排名',
        conditions: '',
        status: 'insufficient',
        citations: [],
      },
    ],
    warnings: ['仅比较提供的文本片段。'],
    usage: { model_calls: 1, tokens_used: 700 },
  };
}
async function openComparison() {
  const user = userEvent.setup();
  render(<App />);
  await screen.findByRole('region', { name: '检索问答' });
  await user.click(screen.getByText('高级工具', { selector: 'summary' }));
  await user.click(screen.getByRole('button', { name: '论文对比' }));
  return user;
}

describe('evidence-backed paper comparison', () => {
  it('requires two sources, sends selected fields and opens a cell citation in stored text', async () => {
    const workspace = comparisonWorkspace();
    const result = comparisonResult();
    const fetcher = mockWorkspace(workspace, {
      route: (path, init) => {
        if (path.endsWith('/compare') && init?.method === 'POST') {
          workspace.comparisons = [result];
          return response(result, 201);
        }
      },
    });
    const user = await openComparison();
    const generate = screen.getByRole('button', { name: '生成并保存对比' });
    expect(generate).toBeDisabled();
    await user.click(screen.getByLabelText('选择资料 检索论文 1'));
    expect(generate).toBeDisabled();
    await user.click(screen.getByLabelText('选择资料 检索论文 2'));
    await user.type(screen.getByLabelText('比较关注点（可选）'), '比较检索方法');
    expect(generate).toBeEnabled();
    await user.click(generate);
    const resultRegion = await screen.findByRole('region', { name: '论文比较结果' });
    expect(within(resultRegion).getByText('在统一测试集上比较方法')).toBeInTheDocument();
    expect(within(resultRegion).getByText('仅提供部分片段')).toBeInTheDocument();
    expect(within(resultRegion).getByText('片段未找到')).toBeInTheDocument();
    expect(within(resultRegion).queryByText('不应显示的无引文结论')).not.toBeInTheDocument();
    expect(within(resultRegion).queryByText('不应显示的无证据排名')).not.toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledWith(
      `/api/projects/${project.id}/compare`,
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          document_ids: ['doc-1', 'doc-2'],
          fields: ['method', 'datasets', 'experimental_setup', 'metrics', 'limitations'],
          question: '比较检索方法',
        }),
      }),
    );
    await user.click(within(resultRegion).getByRole('button', { name: '检索论文 1 方法 查看引文 1' }));
    const dialog = screen.getByRole('dialog', { name: '检索论文 1' });
    expect(within(dialog).getByText('使用相同测试集比较检索方法。').tagName).toBe('MARK');
  });

  it('preserves selection and question after an API failure without inventing comparison content', async () => {
    mockWorkspace(comparisonWorkspace(), {
      route: (path) =>
        path.endsWith('/compare') ? response({ detail: '模型服务暂不可用' }, 503) : undefined,
    });
    const user = await openComparison();
    await user.click(screen.getByLabelText('选择资料 检索论文 1'));
    await user.click(screen.getByLabelText('选择资料 检索论文 2'));
    await user.type(screen.getByLabelText('比较关注点（可选）'), '保留我的问题');
    await user.click(screen.getByRole('button', { name: '生成并保存对比' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('模型服务暂不可用');
    expect(screen.getByLabelText('选择资料 检索论文 1')).toBeChecked();
    expect(screen.getByLabelText('比较关注点（可选）')).toHaveValue('保留我的问题');
    expect(screen.queryByRole('region', { name: '论文比较结果' })).not.toBeInTheDocument();
  });

  it('allows reading saved comparisons without a model and clears them on project change', async () => {
    const workspace = comparisonWorkspace();
    workspace.comparisons = [comparisonResult()];
    const other = makeWorkspace({ ...project, id: 'p-empty', title: '没有比较记录的课题' });
    mockWorkspace(workspace, { config: { ...settings, model_configured: false }, extra: [other] });
    const user = await openComparison();
    expect(screen.getByRole('region', { name: '论文比较结果' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '生成并保存对比' })).toBeDisabled();
    await user.selectOptions(screen.getByLabelText('选择课题'), 'p-empty');
    expect(await screen.findByText('当前还没有资料，请先在资料库导入论文。')).toBeInTheDocument();
    expect(screen.queryByRole('region', { name: '论文比较结果' })).not.toBeInTheDocument();
  });
});
