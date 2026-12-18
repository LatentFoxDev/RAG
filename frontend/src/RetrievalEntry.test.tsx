import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { ChatView } from './ResearchViews';
import type { ViewProps } from './context';
import { makeWorkspace, response, settings } from './test/workspaceFixtures';

function viewProps(): ViewProps {
  return {
    workspace: makeWorkspace(),
    settings: { ...settings, capabilities: { semantic_search: true } },
    busy: '',
    perform: async (_key, task) => {
      await task();
      return true;
    },
    refresh: vi.fn(async () => {}),
    navigate: vi.fn(),
    openDocument: vi.fn(),
  };
}

describe('retrieval entry', () => {
  it('opens diagnostics on request and only submits retrieval or model calls on explicit send', async () => {
    const props = viewProps();
    const hit = {
      id: 'chunk-1',
      document_id: 'doc-1',
      title: '评测记录',
      text: '固定查询集合后比较检索效果。',
      locator: '正文 · 字符 1–16',
      score: 0.03,
      bm25_rank: 2,
      semantic_rank: 1,
      bm25_score: 1.4,
      semantic_score: 0.8,
      fusion_score: 0.03,
    };
    const fetcher = vi.fn(async (input: RequestInfo | URL) => {
      if (String(input).endsWith('/retrieve/diagnose'))
        return response({
          results: [hit],
          trace: {
            mode: 'rrf',
            corpus_chunks: 8,
            candidate_count: 5,
            document_count: 1,
            elapsed_ms: 20,
            warnings: [],
          },
        });
      if (String(input).endsWith('/chat')) return response({ answer: 'test' });
      return response({ detail: 'Unexpected route' }, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(<ChatView {...props} initialMode="retrieve" />);

    expect(screen.getByRole('region', { name: '检索问答' })).toBeInTheDocument();
    expect(screen.queryByLabelText('检索方式')).not.toBeInTheDocument();
    await user.click(screen.getByLabelText('更多工具'));
    await user.click(screen.getByRole('button', { name: '打开高级检索诊断' }));
    expect(screen.getByLabelText('检索诊断')).toBeChecked();
    expect(screen.getByLabelText('检索方式')).toHaveValue('bm25');
    await user.selectOptions(screen.getByLabelText('检索方式'), 'rrf');
    await user.type(screen.getByLabelText('本地检索关键词'), '检索效果');
    expect(fetcher).not.toHaveBeenCalled();

    await user.click(screen.getByRole('button', { name: '检索资料' }));
    const result = await screen.findByRole('button', { name: /相关片段 1/ });
    expect(fetcher).toHaveBeenCalledExactlyOnceWith(
      `/api/projects/${props.workspace.project.id}/retrieve/diagnose`,
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({ query: '检索效果', limit: 8, mode: 'rrf' }),
      }),
    );
    await user.click(result);
    expect(props.openDocument).toHaveBeenCalledWith('doc-1', hit.text, hit.locator);

    await user.click(screen.getByRole('button', { name: '循证问答' }));
    expect(fetcher).toHaveBeenCalledTimes(1);
    await user.clear(screen.getByLabelText('课题问题'));
    await user.type(screen.getByLabelText('课题问题'), '哪些条件需要固定？');
    expect(fetcher).toHaveBeenCalledTimes(1);
    await user.click(screen.getByRole('button', { name: '发送问题' }));
    await waitFor(() => expect(props.refresh).toHaveBeenCalledOnce());
    expect(fetcher).toHaveBeenLastCalledWith(
      `/api/projects/${props.workspace.project.id}/chat`,
      expect.objectContaining({ method: 'POST', body: JSON.stringify({ message: '哪些条件需要固定？' }) }),
    );
  });

  it('keeps the original chat default and supports retrieval without a configured main model', async () => {
    const props = viewProps();
    props.settings = { ...props.settings!, model_configured: false };
    const fetcher = vi.fn();
    vi.stubGlobal('fetch', fetcher);
    const user = userEvent.setup();
    render(<ChatView {...props} />);
    expect(screen.getByRole('heading', { name: '课题问答' })).toBeInTheDocument();
    await user.type(screen.getByLabelText('课题问题'), '检索');
    expect(screen.getByRole('button', { name: '发送问题' })).toBeDisabled();
    await user.click(screen.getByRole('button', { name: '本地检索' }));
    expect(screen.getByLabelText('检索问题')).toHaveValue('检索');
    expect(screen.getByRole('button', { name: '检索资料' })).toBeEnabled();
    expect(fetcher).not.toHaveBeenCalled();
  });
});
