import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { MultimodalView } from './MultimodalView';
import { makeWorkspace, response } from './test/workspaceFixtures';

vi.mock('./api', async (importOriginal) => {
  const original = await importOriginal<typeof import('./api')>();
  return { ...original, imageObjectUrl: vi.fn(async () => 'blob:test-page') };
});

describe('paper page retrieval', () => {
  it('indexes only on request, explains ranks and clears old results after a failed search', async () => {
    URL.revokeObjectURL = vi.fn();
    let indexed = 0;
    let searches = 0;
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/status'))
        return response({
          configured: true,
          model: 'local',
          documents: [{ document_id: 'd1', title: '论文', pages: 1, indexed_pages: indexed }],
        });
      if (url.endsWith('/index/d1')) {
        indexed = 1;
        return response({ indexed_now: 1 });
      }
      if (url.endsWith('/retrieve')) {
        searches += 1;
        if (searches > 1) return response({ detail: '索引不可用' }, 503);
        expect(JSON.parse(String(init?.body))).toEqual({ query: '模型曲线', mode: 'hybrid', limit: 8 });
        return response({
          results: [
            {
              id: 'd1:p1',
              document_id: 'd1',
              page_number: 1,
              title: '论文',
              text: '原页文字',
              locator: '第 1 页',
              score: 0.03,
              ranks: { lexical: 1, text_to_image: 2 },
            },
          ],
          trace: {
            page_count: 1,
            indexed_pages: 1,
            channels: ['lexical', 'text_to_image'],
            warnings: ['请核对原页'],
          },
        });
      }
      return response({ detail: 'unexpected' }, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    const perform = vi.fn(async (_key: string, task: () => Promise<unknown>) => {
      try {
        await task();
        return true;
      } catch {
        return false;
      }
    });
    const user = userEvent.setup();
    render(<MultimodalView workspace={makeWorkspace()} perform={perform} onBack={() => {}} />);
    expect(await screen.findByText('视觉索引 0/1 页')).toBeInTheDocument();
    expect(fetcher.mock.calls.filter(([, init]) => init?.method === 'POST')).toHaveLength(0);
    await user.click(screen.getByRole('button', { name: '建立或继续索引' }));
    expect(await screen.findByText('视觉索引 1/1 页')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('检索方式'), 'hybrid');
    await user.type(screen.getByLabelText('检索问题'), '模型曲线');
    await user.click(screen.getByRole('button', { name: '检索论文页面' }));
    expect(await screen.findByText('页面文字：1 · 文字找图：2')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: '论文第 1 页原图' })).toBeInTheDocument();
    await user.click(screen.getByText('查看排序分数'));
    expect(screen.getByText(/本次排序：0.0300/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '检索论文页面' }));
    await waitFor(() => expect(screen.queryByText('原页文字')).not.toBeInTheDocument());
  });

  it('allows a picture-only query and disables it for the text-only mode', async () => {
    vi.stubEnv('VITE_IMAGE_QUERY', '1');
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      if (String(input).endsWith('/status'))
        return response({ configured: true, model: 'local', documents: [] });
      if (String(input).endsWith('/retrieve')) {
        const body = JSON.parse(String(init?.body));
        expect(body.query).toBe('');
        expect(body.image_base64).toBe('YWJj');
        return response({
          results: [],
          trace: { page_count: 0, indexed_pages: 0, channels: [], warnings: [] },
        });
      }
      return response({}, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    const perform = async (_key: string, task: () => Promise<unknown>) => {
      await task();
      return true;
    };
    const user = userEvent.setup();
    render(<MultimodalView workspace={makeWorkspace()} perform={perform} onBack={() => {}} />);
    await screen.findByText('当前课题还没有保存过 PDF 原件。请先在资料库上传 PDF。');
    await user.selectOptions(screen.getByLabelText('检索方式'), 'hybrid');
    await user.upload(
      screen.getByLabelText('可选：上传一张图片寻找相似页面'),
      new File(['abc'], 'query.png', { type: 'image/png' }),
    );
    await user.click(screen.getByRole('button', { name: '检索论文页面' }));
    expect(await screen.findByText('没有找到匹配的页面。')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('检索方式'), 'lexical');
    expect(screen.getByRole('button', { name: '检索论文页面' })).toBeDisabled();
  });

  it('exposes the separately indexed multi-vector model and its page ranks', async () => {
    URL.revokeObjectURL = vi.fn();
    let count: number | null = null;
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith('/status'))
        return response({
          configured: true,
          model: 'local',
          colsmol_configured: true,
          colsmol_loaded: count !== null,
          documents: [
            { document_id: 'd1', title: '文献', pages: 1, indexed_pages: 0, late_indexed_pages: count },
          ],
        });
      if (url.endsWith('/colsmol/index/d1')) {
        count = 1;
        return response({ indexed_now: 1 });
      }
      if (url.endsWith('/retrieve')) {
        expect(JSON.parse(String(init?.body)).mode).toBe('colsmol');
        return response({
          results: [
            {
              id: 'd1:p1',
              document_id: 'd1',
              page_number: 1,
              title: '文献',
              text: '模型结构',
              locator: '第 1 页',
              score: 7,
              ranks: { colsmol: 1 },
            },
          ],
          trace: { page_count: 1, indexed_pages: 1, channels: ['colsmol'], warnings: [] },
        });
      }
      return response({}, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    const perform = async (_key: string, task: () => Promise<unknown>) => {
      await task();
      return true;
    };
    const user = userEvent.setup();
    render(<MultimodalView workspace={makeWorkspace()} perform={perform} onBack={() => {}} />);
    expect(await screen.findByText('文档多向量索引 未检查')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '建立或检查多向量索引' }));
    expect(await screen.findByText('文档多向量索引 1/1 页')).toBeInTheDocument();
    await user.selectOptions(screen.getByLabelText('检索方式'), 'colsmol');
    expect(screen.queryByLabelText('可选：上传一张图片寻找相似页面')).not.toBeInTheDocument();
    await user.type(screen.getByLabelText('检索问题'), '模型结构');
    await user.click(screen.getByRole('button', { name: '检索论文页面' }));
    expect(await screen.findByText('文档多向量：1')).toBeInTheDocument();
  });
});
