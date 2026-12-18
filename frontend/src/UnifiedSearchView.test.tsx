import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { UnifiedSearchView } from './UnifiedSearchView';
import { makeWorkspace, response } from './test/workspaceFixtures';

describe('unified search', () => {
  it('uses one automatic search and exposes the stored text and warnings', async () => {
    vi.stubEnv('VITE_IMAGE_QUERY', undefined);
    const workspace = makeWorkspace();
    const openDocument = vi.fn();
    const fetcher = vi.fn(async () =>
      response({
        results: [
          {
            id: 'chunk:1',
            kind: 'chunk',
            document_id: 'd1',
            title: '原始论文',
            text: '实验原文',
            locator: '正文 · 字符 1–4',
            quote: '实验原文',
            chunk_locator: '正文 · 字符 1–4',
            ranks: { text: 1 },
            retrieval_rank: 3,
            rerank_score: 0.42,
          },
        ],
        trace: {
          warnings: ['页面相关性分数不能证明图表结论，请打开原页核对。'],
          text_semantic_configured: true,
          indexed_now: { visual: 0, image: 0 },
          multimodal_rerank: {
            status: 'completed',
            candidates: 10,
            page_candidates: 6,
            model: 'Qwen3-VL-Reranker-8B（远程服务）',
          },
          multimodal_rerank_remote: true,
        },
      }),
    );
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(
      <UnifiedSearchView
        workspace={workspace}
        perform={async (_key, task) => {
          await task();
          return true;
        }}
        openDocument={openDocument}
        query="实验问题"
        onQueryChange={() => {}}
        onChat={() => {}}
        onAdvanced={() => {}}
      />,
    );

    expect(screen.queryByLabelText('检索方式')).not.toBeInTheDocument();
    expect(screen.queryByLabelText('检索图片')).not.toBeInTheDocument();
    expect(screen.queryByText('添加图片')).not.toBeInTheDocument();
    await user.click(screen.getByLabelText('更多工具'));
    await user.click(screen.getByText('运行说明'));
    expect(screen.getByText(/候选文字和页面图片会发送至重排服务/)).toBeVisible();
    expect(fetcher).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(fetcher).toHaveBeenCalledExactlyOnceWith(
      `/api/projects/${workspace.project.id}/retrieve/unified`,
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ query: '实验问题', limit: 8 }) }),
    );
    const details = await screen.findByText('检索详情');
    expect(screen.queryByText('部分步骤未完成')).not.toBeInTheDocument();
    expect(screen.getByText(/请打开原页核对/)).not.toBeVisible();
    await user.click(details);
    expect(screen.getByText(/关键词与语义混合检索/)).toBeVisible();
    expect(screen.getByText(/请打开原页核对/)).toBeVisible();
    expect(screen.getByText(/已对 10 条候选进行多模态重排/)).toHaveTextContent('6 条包含论文页面图片');
    expect(screen.getByText(/已对 10 条候选进行多模态重排/)).toHaveTextContent('远程服务');
    expect(screen.getByText(/已对 10 条候选进行多模态重排/)).toHaveTextContent('Qwen3-VL-Reranker-8B');
    await user.click(screen.getByText('查看 1 条证据'));
    const article = screen.getByRole('article');
    expect(within(article).getByText('原始论文')).toBeInTheDocument();
    await user.click(within(article).getByText('查看命中来源'));
    expect(within(article).getByText(/重排前融合排名：第 3 名/)).toHaveTextContent('重排分数：0.420');
    await user.click(within(article).getByRole('button', { name: '查看文字原文' }));
    expect(openDocument).toHaveBeenCalledWith('d1', '实验原文', '正文 · 字符 1–4');
  });

  it('keeps the warning badge when reranking fails', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        response({
          results: [
            {
              id: 'chunk:1',
              kind: 'chunk',
              document_id: 'd1',
              title: '原始论文',
              text: '实验原文',
              locator: '正文',
              ranks: { text: 1 },
            },
          ],
          trace: {
            warnings: ['多模态重排未完成，已保留原检索排序。'],
            indexed_now: { visual: 0, image: 0 },
            multimodal_rerank: { status: 'failed', candidates: 1 },
          },
        }),
      ),
    );
    const user = userEvent.setup();
    render(
      <UnifiedSearchView
        workspace={makeWorkspace()}
        perform={async (_key, task) => {
          await task();
          return true;
        }}
        openDocument={() => {}}
        query="实验问题"
        onQueryChange={() => {}}
        onChat={() => {}}
        onAdvanced={() => {}}
      />,
    );
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByText('部分步骤未完成')).toBeVisible();
    await user.click(screen.getByText('检索详情'));
    expect(screen.getByText(/已保留原检索排序/)).toBeVisible();
  });

  it('shows three separately locatable excerpts on one page result', async () => {
    const openDocument = vi.fn();
    const text_evidence = [
      { chunk_id: 'c1', quote: '测试集指标图注', locator: '第 1 页 · 字符 1–8' },
      { chunk_id: 'c2', quote: '实验设置原文', locator: '第 1 页 · 字符 11–18' },
      { chunk_id: 'c3', quote: '消融结果原文', locator: '第 1 页 · 字符 21–28' },
    ];
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        response({
          results: [
            {
              id: 'd1:p1',
              kind: 'page',
              page_number: 1,
              document_id: 'd1',
              title: '原始论文',
              text: '提取的页面文字',
              locator: '第 1 页',
              quote: text_evidence[0].quote,
              chunk_locator: text_evidence[0].locator,
              text_evidence,
              ranks: { text: 1, visual: 1 },
            },
          ],
          trace: { warnings: [], indexed_now: { visual: 0, image: 0 } },
        }),
      ),
    );
    const user = userEvent.setup();
    render(
      <UnifiedSearchView
        workspace={makeWorkspace()}
        perform={async (_key, task) => {
          await task();
          return true;
        }}
        openDocument={openDocument}
        query="实验问题"
        onQueryChange={() => {}}
        onChat={() => {}}
        onAdvanced={() => {}}
      />,
    );

    await user.click(screen.getByRole('button', { name: '检索资料' }));
    await user.click(await screen.findByText('查看 1 条证据'));
    const article = screen.getByRole('article');
    await user.click(within(article).getByText('查看 3 段命中文字'));
    for (const excerpt of text_evidence) {
      expect(within(article).getByText(excerpt.quote)).toBeVisible();
    }
    await user.click(within(article).getByRole('button', { name: '查看原文 · 第 1 页 · 字符 21–28' }));
    expect(openDocument).toHaveBeenCalledWith('d1', '消融结果原文', '第 1 页 · 字符 21–28');
  });
});
