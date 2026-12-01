import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { UnifiedSearchView } from './UnifiedSearchView';
import { makeWorkspace, response } from './test/workspaceFixtures';

describe('unified search', () => {
  it('uses one automatic search and exposes the stored text and warnings', async () => {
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
          warnings: ['文字语义模型未启用'],
          indexed_now: { visual: 0, image: 0 },
          text_rerank: {
            status: 'completed',
            reason: null,
            remote: true,
            rounds: [{ status: 'completed', candidates: 80, model: 'QASPER 微调 BGE' }],
          },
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
    await user.click(screen.getByLabelText('更多工具'));
    await user.click(screen.getByText('运行说明'));
    expect(screen.getByText(/候选文字和页面图片会发送至重排服务/)).toBeVisible();
    expect(fetcher).not.toHaveBeenCalled();
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(fetcher).toHaveBeenCalledExactlyOnceWith(
      `/api/projects/${workspace.project.id}/retrieve/unified`,
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ query: '实验问题', limit: 8 }) }),
    );
    expect(await screen.findByText('部分步骤未完成')).toBeVisible();
    expect(screen.getByText('文字语义模型未启用')).not.toBeVisible();
    await user.click(screen.getByText('检索详情'));
    expect(screen.getByText('文字语义模型未启用')).toBeVisible();
    expect(screen.getByText(/文字候选已完成 CrossEncoder 重排/)).toHaveTextContent('QASPER 微调 BGE');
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

  it('explains model use and shows grounded follow-up decisions without claiming proof', async () => {
    const workspace = makeWorkspace();
    vi.stubGlobal(
      'fetch',
      vi.fn(async () =>
        response({
          results: [
            {
              id: 'chunk:1',
              kind: 'chunk',
              document_id: 'd1',
              title: '论文原文',
              text: 'Lumen 方法。',
              locator: '正文',
              quote: 'Lumen 方法。',
              chunk_locator: '正文',
              ranks: { text: 1 },
              round_hits: [
                { round: 1, rank: 1 },
                { round: 2, rank: 3 },
              ],
            },
          ],
          trace: {
            warnings: [],
            indexed_now: { visual: 0, image: 0 },
            multi_round: {
              status: 'incomplete',
              stop_reason: 'no_new_top_candidates',
              model_attempts: 2,
              model_tokens: 500,
              aspects: [{ aspect_id: 'a', description: '核对评估基准', status: 'open', evidence: [] }],
              rounds: [
                { round: 1, query: '研究问题', gap: null, candidates: 4, new_top20: null },
                { round: 2, query: 'Lumen 数据集', gap: '核对评估基准', candidates: 4, new_top20: 0 },
              ],
            },
          },
        }),
      ),
    );
    const user = userEvent.setup();
    render(
      <UnifiedSearchView
        workspace={workspace}
        perform={async (_key, task) => {
          await task();
          return true;
        }}
        openDocument={() => {}}
        query="研究问题"
        onQueryChange={() => {}}
        onChat={() => {}}
        onAdvanced={() => {}}
        modelConfigured
      />,
    );
    await user.click(screen.getByLabelText('更多工具'));
    await user.click(screen.getByText('运行说明'));
    expect(screen.getByText(/将问题和少量候选原文发送给已配置的主模型/)).toBeVisible();
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    await user.click(await screen.findByText('检索详情'));
    await user.click(await screen.findByText('查看检索过程 · 2 轮'));
    expect(screen.getByText(/补检前 20 个候选没有此前未见的结果/)).toBeVisible();
    expect(screen.getByText(/Lumen 数据集/)).toBeVisible();
    expect(screen.getByText(/核对评估基准：尚待核对/)).toBeVisible();
    expect(screen.getByText(/模型请求 2 次/)).toHaveTextContent('500 tokens');
    expect(screen.getByText('原文可以定位，不代表它一定支持模型判断。')).toBeVisible();
  });
});
