import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import App from './App';
import { makeWorkspace, mockWorkspace, project, response, settings } from './test/workspaceFixtures';

function retrievalWorkspace() {
  const workspace = makeWorkspace();
  workspace.documents = [
    {
      id: 'doc-1',
      project_id: project.id,
      title: '检索实验原文',
      content: '研究设置。固定测试集后比较检索召回率。还需要重复实验。',
      kind: 'pdf',
      authors: [],
      url: '',
      year: 2024,
      metadata: {},
      created_at: project.created_at,
    },
    {
      id: 'doc-2',
      project_id: project.id,
      title: '待补年份笔记',
      content: '另一个实验尚未标注年份。',
      kind: 'text',
      authors: [],
      url: '',
      year: null,
      metadata: {},
      created_at: project.created_at,
    },
  ];
  return workspace;
}
const result = {
  id: 'chunk-1',
  document_id: 'doc-1',
  title: '检索实验原文',
  text: '固定测试集后比较检索召回率。',
  locator: '第 2 页',
  score: 0.03125,
  bm25_rank: 2,
  semantic_rank: null,
  bm25_score: 1.42,
  semantic_score: null,
  fusion_score: 0.03125,
};
const trace = {
  mode: 'rrf',
  corpus_chunks: 14,
  candidate_count: 9,
  document_count: 1,
  elapsed_ms: 12.3,
  warnings: ['诊断未应用学习排序器。'],
};
async function openDiagnostics() {
  const user = userEvent.setup();
  render(<App />);
  await screen.findByRole('region', { name: '检索问答' });
  await user.click(screen.getByRole('button', { name: '检索问答' }));
  await user.click(screen.getByLabelText('更多工具'));
  await user.click(screen.getByRole('button', { name: '打开高级检索诊断' }));
  expect(screen.getByLabelText('检索诊断')).toBeChecked();
  expect(screen.getByLabelText('检索方式')).toBeVisible();
  return user;
}

describe('local retrieval diagnostics', () => {
  it('sends selected sources, years and mode, and displays actual ranks and source locations', async () => {
    const fetcher = mockWorkspace(retrievalWorkspace(), {
      config: { ...settings, capabilities: { semantic_search: true } },
      route: (path) =>
        path.endsWith('/retrieve/diagnose') ? response({ results: [result], trace }) : undefined,
    });
    const user = await openDiagnostics();
    await user.selectOptions(screen.getByLabelText('检索方式'), 'rrf');
    await user.selectOptions(screen.getByLabelText('返回片段数'), '5');
    await user.type(screen.getByLabelText('起始年份'), '2020');
    await user.type(screen.getByLabelText('截止年份'), '2024');
    await user.click(screen.getByText('文献范围：全部课题资料'));
    await user.click(screen.getByLabelText('检索文献 检索实验原文'));
    await user.type(screen.getByLabelText('本地检索关键词'), '召回率');
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const diagnostics = await screen.findByRole('region', { name: '本次检索诊断' });
    expect(within(diagnostics).getByText('9')).toBeInTheDocument();
    expect(within(diagnostics).getByText('14')).toBeInTheDocument();
    expect(within(diagnostics).getByText('12.3 ms')).toBeInTheDocument();
    expect(within(diagnostics).getByText('诊断未应用学习排序器。')).toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledWith(
      `/api/projects/${project.id}/retrieve/diagnose`,
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          query: '召回率',
          limit: 5,
          mode: 'rrf',
          document_ids: ['doc-1'],
          year_from: 2020,
          year_to: 2024,
        }),
      }),
    );
    const item = screen.getByRole('button', { name: /相关片段 1/ });
    expect(within(item).getByText('第 2 名')).toBeInTheDocument();
    expect(within(item).getByText('未进入候选')).toBeInTheDocument();
    expect(within(item).getByText('1.4200')).toBeInTheDocument();
    expect(within(item).getByText('—')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('检索方式'), 'bm25');
    expect(within(diagnostics).getByRole('heading')).toHaveTextContent('RRF 融合检索');
    await user.click(item);
    expect(within(screen.getByRole('dialog', { name: '检索实验原文' })).getByText(result.text).tagName).toBe(
      'MARK',
    );
  });

  it('omits empty filters, shows empty-corpus warnings and returns to the legacy endpoint', async () => {
    const fetcher = mockWorkspace(retrievalWorkspace(), {
      config: { ...settings, model_configured: false },
      route: (path) => {
        if (path.endsWith('/retrieve/diagnose'))
          return response({
            results: [],
            trace: {
              ...trace,
              mode: 'bm25',
              corpus_chunks: 0,
              candidate_count: 0,
              document_count: 0,
              warnings: ['筛选范围内没有可检索片段。'],
            },
          });
        if (path.endsWith('/retrieve')) return response({ results: [result] });
      },
    });
    const user = await openDiagnostics();
    await user.type(screen.getByLabelText('本地检索关键词'), '召回率');
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByText('筛选范围内没有可检索片段。')).toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledWith(
      `/api/projects/${project.id}/retrieve/diagnose`,
      expect.objectContaining({ body: JSON.stringify({ query: '召回率', limit: 8, mode: 'bm25' }) }),
    );
    await user.click(screen.getByLabelText('检索诊断'));
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByRole('button', { name: /相关片段 1/ })).toBeInTheDocument();
    expect(screen.queryByRole('region', { name: '本次检索诊断' })).not.toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledWith(
      `/api/projects/${project.id}/retrieve`,
      expect.objectContaining({ body: JSON.stringify({ query: '召回率', limit: 8 }) }),
    );
  });

  it('keeps the chosen semantic mode and input after an embedding error without a silent fallback', async () => {
    const fetcher = mockWorkspace(retrievalWorkspace(), {
      route: (path, init) => {
        if (!path.endsWith('/retrieve/diagnose')) return;
        return JSON.parse(String(init?.body)).mode === 'bm25'
          ? response({ results: [result], trace: { ...trace, mode: 'bm25' } })
          : response({ detail: '需要先配置 Embedding 服务；未执行词面替代。' }, 502);
      },
    });
    const user = await openDiagnostics();
    await user.type(screen.getByLabelText('本地检索关键词'), '保留我的查询');
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    await screen.findByRole('region', { name: '本次检索诊断' });
    await user.selectOptions(screen.getByLabelText('检索方式'), 'vector');
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('未执行词面替代');
    expect(screen.getByLabelText('检索方式')).toHaveValue('vector');
    expect(screen.getByLabelText('本地检索关键词')).toHaveValue('保留我的查询');
    expect(screen.queryByRole('region', { name: '本次检索诊断' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /相关片段 1/ })).not.toBeInTheDocument();
    expect(fetcher.mock.calls.some(([path]) => String(path).endsWith('/retrieve'))).toBe(false);
  });

  it('rejects reversed or out-of-range years before sending a diagnostic request', async () => {
    const fetcher = mockWorkspace(retrievalWorkspace());
    const user = await openDiagnostics();
    await user.type(screen.getByLabelText('本地检索关键词'), '年份筛选');
    await user.type(screen.getByLabelText('起始年份'), '2025');
    await user.type(screen.getByLabelText('截止年份'), '2020');
    expect(screen.getByRole('alert')).toHaveTextContent('起始年份不能晚于截止年份');
    expect(screen.getByRole('button', { name: '检索资料' })).toBeDisabled();
    await user.clear(screen.getByLabelText('起始年份'));
    await user.type(screen.getByLabelText('起始年份'), '1499');
    expect(screen.getByRole('alert')).toHaveTextContent('1500–2200');
    expect(fetcher.mock.calls.some(([path]) => String(path).endsWith('/retrieve/diagnose'))).toBe(false);
  });

  it('keeps one query in flight despite repeated keyboard submission', async () => {
    let release!: () => void;
    const pending = new Promise<void>((resolve) => {
      release = resolve;
    });
    let calls = 0;
    mockWorkspace(retrievalWorkspace(), {
      route: async (path) => {
        if (!path.endsWith('/retrieve/diagnose')) return;
        calls++;
        await pending;
        return response({ results: [result], trace });
      },
    });
    const user = await openDiagnostics();
    const input = screen.getByLabelText('本地检索关键词');
    await user.type(input, '固定查询');
    await user.keyboard('{Control>}{Enter}{/Control}{Control>}{Enter}{/Control}');
    await waitFor(() => expect(calls).toBe(1));
    expect(input).toBeDisabled();
    expect(screen.getByLabelText('检索方式')).toBeDisabled();
    expect(screen.getByRole('button', { name: '检索资料' })).toBeDisabled();
    await act(async () => {
      release();
    });
    await screen.findByRole('region', { name: '本次检索诊断' });
    expect(input).toBeEnabled();
  });
});
