import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import App from './App';
import { Markdown } from './components';
import type { Project, Workspace } from './types';

const project: Project = {
  id: 'p1',
  title: '工具调用实验',
  question: '哪些因素影响工具选择？',
  scope: '固定评测任务',
  archived: false,
  created_at: '2026-10-28T00:00:00Z',
  updated_at: '2026-10-28T00:00:00Z',
};
function emptyWorkspace(p = project): Workspace {
  return {
    project: p,
    documents: [],
    claims: [],
    memories: [],
    reports: [],
    experiments: [],
    messages: [],
  };
}
const settings = {
  model_configured: false,
  model_name: '',
  model_base_url: '',
  search_provider: 'openalex',
  search_configured: true,
  ranker_loaded: false,
  api_token_required: false,
  capabilities: { semantic_search: false },
};
function respond(value: unknown, status = 200) {
  return new Response(JSON.stringify(value), { status, headers: { 'Content-Type': 'application/json' } });
}

describe('research workspace workflows', () => {
  it('keeps the conversation and draft on cancel or failure, then deletes only the chosen row', async () => {
    const workspace = emptyWorkspace();
    workspace.conversations = ['当前问题', '之前的问题'].map((title, index) => ({
      title,
      id: 'c' + index,
      project_id: project.id,
      updated_at: project.updated_at,
    }));
    const requests: string[] = [];
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/api/settings') return respond(settings);
      if (path === '/api/projects') return respond([project]);
      if (path === '/api/projects/p1/workspace') return respond(workspace);
      if (init?.method === 'DELETE') {
        requests.push(path);
        return requests.length === 1 ? respond({ detail: '暂时无法删除' }, 409) : respond({ deleted: true });
      }
      return respond({}, 404);
    });
    const user = userEvent.setup();
    render(<App />);
    const remove = await screen.findByRole('button', { name: '删除对话「之前的问题」' });
    const input = screen.getByLabelText('检索问题');
    await user.type(input, '保留草稿');
    await user.click(remove);
    await user.click(screen.getByRole('button', { name: '取消' }));
    expect(requests).toEqual([]);
    await user.click(remove);
    await user.click(screen.getByRole('button', { name: '确认删除对话' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('暂时无法删除');
    expect(remove).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '确认删除对话' }));
    await waitFor(() => expect(remove).not.toBeInTheDocument());
    expect(requests).toEqual(Array(2).fill('/api/projects/p1/conversations/c1'));
    expect(screen.getByLabelText('检索问题')).toHaveValue('保留草稿');
  });

  it('clears the stored selection and returns to welcome after deleting the last project', async () => {
    localStorage.setItem('research-agent-project', project.id);
    localStorage.setItem('conversation:p1', 'old');
    vi.stubGlobal('fetch', async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/api/settings') return respond(settings);
      if (path === '/api/projects') return respond([project]);
      if (path === '/api/projects/p1/workspace') return respond(emptyWorkspace());
      if (path === '/api/projects/p1' && init?.method === 'DELETE') return respond({ deleted: true });
      return respond({}, 404);
    });
    const user = userEvent.setup();
    render(<App />);
    await user.click(await screen.findByRole('button', { name: '删除课题' }));
    await user.click(screen.getByRole('button', { name: '确认删除课题' }));
    expect(await screen.findByRole('button', { name: '创建第一个课题' })).toBeVisible();
    expect(localStorage.getItem('research-agent-project')).toBeNull();
    expect(localStorage.getItem('conversation:p1')).toBeNull();
  });

  it('checks the configured model only on an explicit request and reports the result', async () => {
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/api/settings')
        return respond({
          ...settings,
          model_configured: true,
          model_name: 'fixture',
          multimodal_reranker_configured: true,
          multimodal_reranker_remote: true,
        });
      if (path === '/api/projects') return respond([]);
      if (path === '/api/settings/model-check' && init?.method === 'POST')
        return respond({ status: 'ok', model_calls: 1, reported_tokens: 12, elapsed_ms: 350 });
      return respond({ detail: 'Unexpected route' }, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    render(<App />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole('button', { name: '设置与备份' }));
    expect(screen.queryByText('文字 CrossEncoder 重排')).not.toBeInTheDocument();
    expect(screen.getByText('多模态重排').nextElementSibling).toHaveTextContent('远程服务已配置');
    expect(fetcher.mock.calls.some(([path]) => String(path) === '/api/settings/model-check')).toBe(false);
    expect(screen.getByText(/最多调用两次，可能产生费用/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '测试模型连接' }));
    expect(await screen.findByRole('status')).toHaveTextContent('连接成功');
    expect(screen.getByRole('status')).toHaveTextContent('此结果不评价回答质量');
    expect(fetcher.mock.calls.filter(([path]) => String(path) === '/api/settings/model-check')).toHaveLength(
      1,
    );
  });

  it('creates a real project through the API and loads its workspace', async () => {
    let list: Project[] = [];
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/api/settings') return respond(settings);
      if (path === '/api/projects' && init?.method === 'POST') {
        const body = JSON.parse(String(init.body));
        list = [{ ...project, ...body }];
        return respond(list[0]);
      }
      if (path === '/api/projects') return respond(list);
      if (path === '/api/projects/p1/workspace') return respond(emptyWorkspace(list[0]));
      return respond({ detail: 'Unexpected route' }, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    render(<App />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole('button', { name: '创建第一个课题' }));
    const modal = screen.getByRole('dialog', { name: '创建研究课题' });
    await user.type(within(modal).getByLabelText('课题名称'), '小模型工具选择');
    await user.type(within(modal).getByLabelText('核心研究问题'), '工具描述长度如何影响选择准确率？');
    await user.click(within(modal).getByRole('button', { name: '创建课题' }));
    expect(await screen.findByRole('heading', { name: '资料库' })).toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: '选择课题' })).toHaveValue('p1');
    expect(fetcher).toHaveBeenCalledWith(
      '/api/projects',
      expect.objectContaining({
        method: 'POST',
        body: JSON.stringify({
          title: '小模型工具选择',
          question: '工具描述长度如何影响选择准确率？',
          scope: '',
        }),
      }),
    );
  });

  it('keeps document import available when the model is missing and preserves failed input', async () => {
    const workspace = emptyWorkspace();
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/api/settings') return respond(settings);
      if (path === '/api/projects') return respond([project]);
      if (path.endsWith('/workspace')) return respond(workspace);
      if (path.endsWith('/documents') && init?.method === 'POST')
        return respond({ detail: '资料内容超过允许大小' }, 413);
      return respond({ detail: 'Unexpected route' }, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    render(<App />);
    const user = userEvent.setup();
    expect(await screen.findByLabelText('检索问题')).toBeVisible();
    expect(screen.queryByText(/主模型尚未配置。资料导入/)).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '资料库' }));
    await user.click(screen.getByRole('button', { name: '粘贴一段文本' }));
    const modal = screen.getByRole('dialog', { name: '导入资料' });
    await user.type(within(modal).getByLabelText('资料标题'), '观察笔记');
    await user.type(within(modal).getByLabelText('原始文本'), '固定数据集后再开展对照实验。');
    await user.click(within(modal).getByRole('button', { name: '保存到资料库' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('资料内容超过允许大小');
    expect(within(modal).getByLabelText('原始文本')).toHaveValue('固定数据集后再开展对照实验。');
    await user.click(within(modal).getByRole('button', { name: '关闭弹窗' }));
    expect(screen.getByRole('button', { name: '导入资料' })).toBeEnabled();
  });

  it('supports local retrieval without a model and opens the stored source at its quote', async () => {
    const workspace = emptyWorkspace();
    workspace.documents = [
      {
        id: 'd1',
        project_id: 'p1',
        title: '实验原始记录',
        url: '',
        authors: [],
        year: null,
        kind: 'text',
        content: '条件相同。模型 A 正确率为 0.8。需要重复测量。',
        created_at: '2026-10-28T00:00:00Z',
        metadata: {},
      },
    ];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const path = String(input);
        if (path === '/api/settings') return respond(settings);
        if (path === '/api/projects') return respond([project]);
        if (path.endsWith('/workspace')) return respond(workspace);
        if (path.endsWith('/retrieve/unified'))
          return respond({
            results: [
              {
                id: 'c1',
                kind: 'chunk',
                document_id: 'd1',
                title: '实验原始记录',
                text: '模型 A 正确率为 0.8。',
                locator: '段落 1',
                quote: '模型 A 正确率为 0.8。',
                chunk_locator: '段落 1',
                ranks: { text: 1 },
                score: 0.84,
              },
            ],
            trace: { warnings: [], indexed_now: { visual: 0, image: 0 } },
          });
        return respond({ detail: 'Unexpected route' }, 404);
      }),
    );
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.type(screen.getByLabelText('检索问题'), '正确率');
    await user.click(screen.getByRole('button', { name: '检索资料' }));
    await user.click(await screen.findByText('查看 1 条证据'));
    await user.click(await screen.findByRole('button', { name: '查看文字原文' }));
    const modal = screen.getByRole('dialog', { name: '实验原始记录' });
    expect(within(modal).getByText('模型 A 正确率为 0.8。').tagName).toBe('MARK');
  });

  it('shows a service failure without silently creating demo content', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')));
    render(<App />);
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('无法连接本地服务'));
    expect(screen.getByRole('button', { name: '载入教学示例' })).toBeDisabled();
    expect(screen.queryByText(project.title)).not.toBeInTheDocument();
  });

  it('retries loading a previously selected workspace after a disconnected start', async () => {
    localStorage.setItem('research-agent-project', 'p1');
    let online = false;
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        if (!online) throw new TypeError('offline');
        const path = String(input);
        return respond(
          path === '/api/settings' ? settings : path === '/api/projects' ? [project] : emptyWorkspace(),
        );
      }),
    );
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('button', { name: '重新连接' });
    online = true;
    await user.click(screen.getByRole('button', { name: '重新连接' }));
    expect(await screen.findByRole('region', { name: '检索问答' })).toBeInTheDocument();
  });

  it('keeps search, documents, project editing and settings in the RAG workspace', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const path = String(input);
        return respond(
          path === '/api/settings' ? settings : path === '/api/projects' ? [project] : emptyWorkspace(),
        );
      }),
    );
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    const main = screen.getByRole('navigation', { name: '主要功能' });
    expect(
      within(main)
        .getAllByRole('button')
        .map((button) => button.textContent),
    ).toEqual(['检索问答', '资料库']);
    expect(screen.queryByText('高级工具')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: '设置与备份' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: '编辑课题' }));
    const dialog = screen.getByRole('dialog', { name: '编辑课题' });
    expect(within(dialog).getByLabelText('课题名称', { exact: true })).toHaveValue(project.title);
    await user.click(within(dialog).getByRole('button', { name: '关闭弹窗' }));
    await user.click(within(main).getByRole('button', { name: '资料库' }));
    expect(screen.getByRole('heading', { name: '资料库' })).toBeInTheDocument();
  });

  it('renders model markdown without executable HTML, remote images, or dangerous links', () => {
    const { container } = render(
      <Markdown>
        {
          '<script>alert(1)</script>\n\n[危险链接](javascript:alert(1))\n\n![远程图片](https://example.org/tracking.png)\n\n[论文](https://example.org/paper)'
        }
      </Markdown>,
    );
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();
    expect(container.querySelector('a[href^="javascript:"]')).toBeNull();
    expect(screen.getByRole('link', { name: '论文' })).toHaveAttribute('rel', 'noopener noreferrer');
  });
});
