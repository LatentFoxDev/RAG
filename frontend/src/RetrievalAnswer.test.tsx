import { useState } from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { UnifiedSearchView } from './UnifiedSearchView';
import { makeWorkspace, response } from './test/workspaceFixtures';
import type { Workspace } from './types';

const result = {
  id: 'chunk:c1',
  kind: 'chunk',
  document_id: 'd1',
  chunk_id: 'c1',
  title: '位置效应论文',
  text: '关键证据位于中间时，所测模型表现下降。',
  quote: '关键证据位于中间时，所测模型表现下降。',
  locator: '第 2 页',
  chunk_locator: '第 2 页',
  ranks: { text: 1 },
};
const searchResult = {
  snapshot_id: 'snapshot-1',
  results: [result],
  trace: { warnings: [], indexed_now: { visual: 0, image: 0 } },
};
const answerResult = {
  snapshot_id: 'snapshot-1',
  answer: '在这些实验中，中间位置表现较差。[T1]',
  citations: [
    { source_id: 'T1', document_id: 'd1', chunk_id: 'c1', quote: result.text, locator: result.locator },
  ],
  visual_references: [],
  verification: { status: 'supported', reason: '结论与所引实验一致。' },
  used_sources: [
    {
      source_id: 'T1',
      kind: 'chunk',
      document_id: 'd1',
      title: result.title,
      text: result.text,
      locator: result.locator,
    },
  ],
};

function Harness({
  workspace = makeWorkspace(),
  modelConfigured = true,
  onOpen = vi.fn(),
  onSaved,
  onFailure = vi.fn(),
}: {
  workspace?: Workspace;
  modelConfigured?: boolean;
  onOpen?: ReturnType<typeof vi.fn>;
  onSaved?: () => Promise<void>;
  onFailure?: ReturnType<typeof vi.fn>;
}) {
  const [query, setQuery] = useState('证据位置有什么影响？');
  return (
    <UnifiedSearchView
      workspace={workspace}
      query={query}
      onQueryChange={setQuery}
      onChat={() => {}}
      onAdvanced={() => {}}
      openDocument={onOpen}
      modelConfigured={modelConfigured}
      onAnswerSaved={onSaved}
      perform={async (_key, task) => {
        try {
          await task();
          return true;
        } catch {
          onFailure();
          return false;
        }
      }}
    />
  );
}

function deferredResponse() {
  let resolve!: (value: Response) => void;
  const promise = new Promise<Response>((done) => {
    resolve = done;
  });
  return { promise, resolve };
}

describe('answer from the retrieved evidence batch', () => {
  it('reuses a server snapshot, displays actual evidence, and opens the precise citation', async () => {
    const open = vi.fn();
    const fetcher = vi.fn(async (url: RequestInfo | URL) =>
      String(url).endsWith('/retrieve/unified') ? response(searchResult) : response(answerResult),
    );
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(<Harness onOpen={open} />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const answer = await screen.findByRole('region', { name: '本次回答' });
    expect(within(answer).getByText(/在这些实验中/)).toBeVisible();
    expect(fetcher).toHaveBeenCalledTimes(2);
    expect(fetcher).toHaveBeenLastCalledWith(
      '/api/projects/p-review/answer-from-retrieval',
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ snapshot_id: 'snapshot-1' }) }),
    );
    expect(fetcher.mock.calls.some(([url]) => String(url).endsWith('/chat'))).toBe(false);
    await user.click(screen.getByText('查看 1 条证据'));
    const evidence = screen.getByRole('article');
    expect(within(evidence).getByText(result.text)).toBeVisible();
    expect(within(evidence).getByText('已提供给模型')).toBeVisible();
    expect(within(evidence).getByText('已引用')).toBeVisible();
    expect(answer.compareDocumentPosition(evidence) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(within(answer).getByText('模型判断有证据支持。结论与所引实验一致。')).not.toBeVisible();
    await user.click(within(answer).getByText('模型核查'));
    expect(within(answer).getByText('模型判断有证据支持。结论与所引实验一致。')).toBeVisible();
    expect(screen.queryByRole('button', { name: '根据这些结果回答' })).not.toBeInTheDocument();
    await user.click(within(answer).getByRole('button', { name: '核对引用 T1' }));
    expect(open).toHaveBeenLastCalledWith('d1', result.text, '第 2 页', undefined);
    expect(fetcher).toHaveBeenCalledTimes(2);
    await user.type(screen.getByLabelText('检索问题'), '新的条件');
    expect(screen.queryByRole('region', { name: '本次回答' })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '根据这些结果回答' })).not.toBeInTheDocument();
  });

  it('prevents repeated submits and ignores an old answer after changing projects', async () => {
    const pending = deferredResponse();
    const fetcher = vi.fn(async (url: RequestInfo | URL) =>
      String(url).endsWith('/retrieve/unified') ? response(searchResult) : pending.promise,
    );
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    const { rerender } = render(<Harness />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const button = screen.getByRole('button', { name: '检索资料' });
    await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2));
    await user.dblClick(button);
    expect(fetcher).toHaveBeenCalledTimes(2);
    expect(button).toBeDisabled();
    expect(screen.getByLabelText('检索问题')).toBeDisabled();
    const next = makeWorkspace();
    next.project = { ...next.project, id: 'p-another' };
    rerender(<Harness workspace={next} />);
    await act(async () => {
      pending.resolve(response(answerResult));
    });
    expect(screen.queryByRole('region', { name: '本次回答' })).not.toBeInTheDocument();
    expect(screen.queryByText('检索结果 · 1 条')).not.toBeInTheDocument();
    expect(screen.getByLabelText('检索问题')).toBeEnabled();
  });

  it('ignores a late retrieval response belonging to a previous project', async () => {
    const pending = deferredResponse();
    vi.stubGlobal(
      'fetch',
      vi.fn(() => pending.promise),
    );
    const user = userEvent.setup();
    const { rerender } = render(<Harness />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const next = makeWorkspace();
    next.project = { ...next.project, id: 'p-next' };
    rerender(<Harness workspace={next} />);
    await act(async () => {
      pending.resolve(response(searchResult));
    });
    expect(screen.queryByText('位置效应论文')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '检索资料' })).toBeEnabled();
  });

  it('clears evidence after selecting an image and requires a new retrieval', async () => {
    vi.stubEnv('VITE_IMAGE_QUERY', '1');
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: RequestInfo | URL) =>
        response(String(url).endsWith('/retrieve/unified') ? searchResult : answerResult),
      ),
    );
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByRole('region', { name: '本次回答' })).toBeVisible();
    await user.upload(
      screen.getByLabelText('检索图片'),
      new File(['image'], 'figure.png', { type: 'image/png' }),
    );
    expect(screen.queryByRole('region', { name: '本次回答' })).not.toBeInTheDocument();
  });

  it('invalidates a stale server snapshot and never silently retrieves again', async () => {
    const fetcher = vi.fn(async (url: RequestInfo | URL) =>
      String(url).endsWith('/retrieve/unified')
        ? response(searchResult)
        : response({ detail: '资料已变化，请重新检索。' }, 409),
    );
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('资料已变化');
    expect(screen.queryByText('检索结果 · 1 条')).not.toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it.each([423, 502])('retries only the same snapshot after a temporary error (%s)', async (status) => {
    let attempt = 0;
    const fetcher = vi.fn(async (url: RequestInfo | URL) => {
      if (String(url).endsWith('/retrieve/unified')) return response(searchResult);
      return ++attempt === 1 ? response({ detail: '模型暂不可用' }, status) : response(answerResult);
    });
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('模型暂不可用');
    await user.click(screen.getByRole('button', { name: '重试回答' }));
    await screen.findByRole('region', { name: '本次回答' });
    expect(fetcher.mock.calls.filter(([url]) => String(url).endsWith('/retrieve/unified'))).toHaveLength(1);
    expect(fetcher.mock.calls.filter(([url]) => String(url).endsWith('/answer-from-retrieval'))).toHaveLength(
      2,
    );
  });

  it.each([false, true])(
    'does not enable answering without a reusable snapshot (model configured: %s)',
    async (modelConfigured) => {
      vi.stubGlobal(
        'fetch',
        vi.fn(async () => response({ ...searchResult, snapshot_id: undefined })),
      );
      const user = userEvent.setup();
      render(<Harness modelConfigured={modelConfigured} />);
      await user.click(screen.getByRole('button', { name: '检索资料' }));
      expect(await screen.findByText('检索结果 · 1 条')).toBeVisible();
      expect(
        screen.getByText(modelConfigured ? /这批结果无法复用，请重新检索/ : /尚未配置回答模型/),
      ).toBeVisible();
    },
  );

  it('does not offer generation for empty results', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => response({ ...searchResult, results: [] })),
    );
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    await waitFor(() => expect(screen.getByText('检索结果 · 0 条')).toBeVisible());
    expect(screen.queryByRole('button', { name: '根据这些结果回答' })).not.toBeInTheDocument();
  });

  it('keeps a successful answer when refreshing history fails', async () => {
    const onFailure = vi.fn();
    const onSaved = vi.fn(async () => {
      throw new Error('refresh failed');
    });
    vi.stubGlobal(
      'fetch',
      vi.fn(async (url: RequestInfo | URL) =>
        String(url).endsWith('/retrieve/unified') ? response(searchResult) : response(answerResult),
      ),
    );
    const user = userEvent.setup();
    render(<Harness onSaved={onSaved} onFailure={onFailure} />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const answer = await screen.findByRole('region', { name: '本次回答' });
    expect(answer).toHaveTextContent('在这些实验中，中间位置表现较差。');
    expect(within(answer).getByRole('button', { name: '核对引用 T1' })).toBeVisible();
    expect(await screen.findByText(/回答已生成，但历史记录刷新失败/)).toBeVisible();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(onFailure).not.toHaveBeenCalled();
    expect(screen.queryByRole('button', { name: '根据这些结果回答' })).not.toBeInTheDocument();
  });

  it('does not leak an old request error into a newly selected project', async () => {
    const pending = deferredResponse();
    const onFailure = vi.fn();
    vi.stubGlobal(
      'fetch',
      vi.fn(() => pending.promise),
    );
    const user = userEvent.setup();
    const { rerender } = render(<Harness onFailure={onFailure} />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const next = makeWorkspace();
    next.project = { ...next.project, id: 'p-next' };
    rerender(<Harness workspace={next} onFailure={onFailure} />);
    await act(async () => {
      pending.resolve(response({ detail: '旧课题发生错误' }, 503));
    });
    expect(onFailure).not.toHaveBeenCalled();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('allows image-only retrieval but requires a written question before answering', async () => {
    vi.stubEnv('VITE_IMAGE_QUERY', '1');
    vi.stubGlobal(
      'fetch',
      vi.fn(async () => response(searchResult)),
    );
    const user = userEvent.setup();
    render(<Harness />);
    await user.clear(screen.getByLabelText('检索问题'));
    await user.upload(
      screen.getByLabelText('检索图片'),
      new File(['image'], 'figure.png', { type: 'image/png' }),
    );
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByText('检索结果 · 1 条')).toBeVisible();
    expect(screen.getByText(/请补充文字问题后重新检索/)).toBeVisible();
  });

  it('fills a suggested question without submitting or inventing a result', async () => {
    const fetcher = vi.fn();
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(<Harness />);
    await user.click(screen.getByRole('button', { name: '实验依据' }));
    expect(screen.getByLabelText('检索问题')).toHaveValue('论文的主要结论由哪些实验支持？');
    expect(screen.getByLabelText('检索问题')).toHaveFocus();
    expect(fetcher).not.toHaveBeenCalled();
    expect(screen.queryByRole('button', { name: '根据这些结果回答' })).not.toBeInTheDocument();
  });

  it('invalidates results when removing an image and allows selecting the same file again', async () => {
    vi.stubEnv('VITE_IMAGE_QUERY', '1');
    const fetcher = vi.fn(async (url: RequestInfo | URL) =>
      response(String(url).endsWith('/retrieve/unified') ? searchResult : answerResult),
    );
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(<Harness />);
    const input = screen.getByLabelText<HTMLInputElement>('检索图片');
    const file = new File(['image'], 'figure.png', { type: 'image/png' });
    await user.upload(input, file);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    expect(await screen.findByRole('region', { name: '本次回答' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: '移除检索图片' }));
    expect(input.files).toHaveLength(0);
    expect(screen.queryByText('figure.png')).not.toBeInTheDocument();
    expect(screen.queryByRole('region', { name: '本次回答' })).not.toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledTimes(2);
    await user.upload(input, file);
    expect(input.files?.[0]).toBe(file);
    expect(screen.getByRole('button', { name: '移除检索图片' })).toBeEnabled();
  });

  it('keeps Enter during Chinese composition and Shift+Enter from submitting a search', async () => {
    const fetcher = vi.fn(async (url: RequestInfo | URL) =>
      response(String(url).endsWith('/retrieve/unified') ? searchResult : answerResult),
    );
    vi.stubGlobal('fetch', fetcher);
    render(<Harness />);
    const input = screen.getByLabelText('检索问题');
    fireEvent.keyDown(input, { key: 'Enter', isComposing: true });
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 229 });
    fireEvent.keyDown(input, { key: 'Enter', shiftKey: true });
    expect(fetcher).not.toHaveBeenCalled();
    fireEvent.keyDown(input, { key: 'Enter' });
    await screen.findByRole('region', { name: '本次回答' });
    expect(fetcher).toHaveBeenCalledTimes(2);
  });

  it('reports a clipboard failure without losing the answer or submitting new model calls', async () => {
    const fetcher = vi.fn(async (url: RequestInfo | URL) =>
      String(url).endsWith('/retrieve/unified') ? response(searchResult) : response(answerResult),
    );
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    const copy = vi.spyOn(navigator.clipboard, 'writeText').mockRejectedValue(new Error('Clipboard denied'));
    render(<Harness />);
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const answer = await screen.findByRole('region', { name: '本次回答' });
    await user.click(within(answer).getByRole('button', { name: '复制回答' }));
    expect(await screen.findByText('复制失败，请选择正文复制')).toBeVisible();
    expect(answer).toHaveTextContent('在这些实验中，中间位置表现较差。');
    expect(copy).toHaveBeenCalledExactlyOnceWith(answerResult.answer);
    expect(fetcher).toHaveBeenCalledTimes(2);
  });
});
