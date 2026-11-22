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
    runs: [],
    experiments: [],
    messages: [],
    schedules: [],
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
  it('checks the configured model only on an explicit request and reports the result', async () => {
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/api/settings')
        return respond({
          ...settings,
          model_configured: true,
          model_name: 'fixture',
          cross_encoder_configured: true,
          cross_encoder_remote: true,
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
    expect(screen.getByText('文字 CrossEncoder 重排').nextElementSibling).toHaveTextContent('远程服务已配置');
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

  it('keeps document and memory work available when the model is missing, and preserves failed input', async () => {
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
    expect(await screen.findByText(/主模型尚未配置，资料导入/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '资料库' }));
    await user.click(screen.getByRole('button', { name: '粘贴一段文本' }));
    const modal = screen.getByRole('dialog', { name: '为研究补充一份资料' });
    await user.type(within(modal).getByLabelText('资料标题'), '观察笔记');
    await user.type(within(modal).getByLabelText('原始文本'), '固定数据集后再开展对照实验。');
    await user.click(within(modal).getByRole('button', { name: '保存到资料库' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('资料内容超过允许大小');
    expect(within(modal).getByLabelText('原始文本')).toHaveValue('固定数据集后再开展对照实验。');
    await user.click(within(modal).getByRole('button', { name: '关闭弹窗' }));
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '研究记忆' }));
    expect(screen.getByRole('button', { name: '新增记忆' })).toBeEnabled();
    await user.click(screen.getByRole('button', { name: '调研任务' }));
    await user.click(screen.getByRole('button', { name: '新建调研' }));
    expect(screen.getByRole('button', { name: '查看模型设置' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: '启动调研' })).not.toBeInTheDocument();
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

  it('opens the stored source directly from a report evidence index without duplicating its title', async () => {
    const workspace = emptyWorkspace();
    const quote = '比较方法时应使用同一份独立测试集。';
    const earlier = `😀历史段落：${quote}\n`;
    const current = `研究说明。${quote}这里没有实际测量结果。`;
    const begin = Array.from(earlier).length + 1;
    const end = begin + Array.from(current).length - 1;
    workspace.documents = [
      {
        id: 'd-report',
        project_id: 'p1',
        title: '实验方法原文',
        content: earlier + current,
        url: '',
        authors: [],
        year: null,
        kind: 'text',
        created_at: project.created_at,
        metadata: {},
      },
    ];
    workspace.claims = [
      {
        id: 'claim-report',
        project_id: 'p1',
        run_id: 'run-report',
        text: '对照方法使用相同的测试数据。',
        status: 'supported',
        reason: '原文说明了评测约束。',
        evidence: [
          {
            document_id: 'd-report',
            quote,
            locator: `段落 2 · 字符 ${begin}–${end}`,
            chunk_span: {
              start: Array.from('研究说明。').length,
              end: Array.from(`研究说明。${quote}`).length,
              offset_basis: 'unicode_codepoints_0based_half_open',
              match_count: 1,
            },
          },
        ],
        reviewed_by: 'human',
        created_at: project.created_at,
      },
    ];
    workspace.reports = [
      {
        id: 'report-1',
        project_id: 'p1',
        run_id: 'run-report',
        title: '方法比较小结',
        body: '# 方法比较小结\n\n控制评测数据后比较方法。[C1]',
        version: 1,
        created_at: project.created_at,
        metadata: { claim_ids: ['claim-report'] },
      },
    ];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL) => {
        const path = String(input);
        return respond(
          path === '/api/settings' ? settings : path === '/api/projects' ? [project] : workspace,
        );
      }),
    );
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '研究报告' }));
    expect(screen.getAllByRole('heading', { name: '方法比较小结' })).toHaveLength(1);
    const index = screen.getByRole('region', { name: '报告证据索引' });
    expect(within(index).getByText('C1')).toBeInTheDocument();
    expect(within(index).getByText('证据支持')).toBeInTheDocument();
    await user.click(within(index).getByRole('button', { name: '查看原文 实验方法原文' }));
    const dialog = screen.getByRole('dialog', { name: '实验方法原文' });
    const highlighted = within(dialog).getByText(quote);
    expect(highlighted.tagName).toBe('MARK');
    expect(highlighted.previousSibling?.textContent).toBe(earlier + '研究说明。');
  });

  it('shows a service failure without silently creating demo content', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('offline')));
    render(<App />);
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('无法连接本地服务'));
    expect(screen.getByRole('button', { name: '载入教学示例' })).toBeDisabled();
    expect(screen.queryByText(project.title)).not.toBeInTheDocument();
  });

  it('pauses, resumes and cancels a task through scoped API actions', async () => {
    const workspace = emptyWorkspace();
    workspace.runs = [
      {
        id: 'r1',
        project_id: 'p1',
        question: '比较两种检索方法',
        mode: 'research',
        status: 'running',
        stage: 'retrieving',
        model_calls: 1,
        tokens_used: 100,
        error: '',
        created_at: project.created_at,
        updated_at: project.updated_at,
        plan: ['比较检索证据'],
        events: [],
        report_id: null,
      },
    ];
    const fetcher = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const path = String(input);
      if (path === '/api/settings') return respond({ ...settings, model_configured: true });
      if (path === '/api/projects') return respond([project]);
      if (path.endsWith('/workspace')) return respond(workspace);
      if (path.startsWith('/api/projects/p1/runs/r1') && init?.method === 'POST') {
        workspace.runs[0].status = path.endsWith('/pause')
          ? 'paused'
          : path.endsWith('/resume')
            ? 'running'
            : 'cancelled';
        return respond(workspace.runs[0]);
      }
      if (path === '/api/projects/p1/runs/r1') return respond(workspace.runs[0]);
      return respond({ detail: 'Unexpected route' }, 404);
    });
    vi.stubGlobal('fetch', fetcher);
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '调研任务' }));
    await user.click(screen.getByRole('button', { name: '暂停' }));
    await user.click(await screen.findByRole('button', { name: '继续' }));
    await user.click(await screen.findByRole('button', { name: '取消任务' }));
    await waitFor(() => expect(screen.queryByRole('button', { name: '取消任务' })).not.toBeInTheDocument());
    for (const action of ['pause', 'resume', 'cancel'])
      expect(fetcher).toHaveBeenCalledWith(
        `/api/projects/p1/runs/r1/${action}`,
        expect.objectContaining({ method: 'POST' }),
      );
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

  it('keeps only search and documents in primary navigation while retaining advanced tools', async () => {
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
    expect(screen.getByRole('button', { name: '调研任务' })).not.toBeVisible();
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    expect(screen.getByRole('button', { name: '调研任务' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: '课题概览' }));
    expect(await screen.findByRole('heading', { name: project.title })).toBeInTheDocument();
    await user.click(within(main).getByRole('button', { name: '资料库' }));
    expect(screen.getByRole('heading', { name: '资料库' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '调研任务' })).not.toBeVisible();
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
