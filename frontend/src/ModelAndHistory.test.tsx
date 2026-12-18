import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import App from './App';
import { makeWorkspace, mockWorkspace, project, response, settings } from './test/workspaceFixtures';

describe('model connection and history', () => {
  it('checks the default local answer model independently of the main provider', async () => {
    const path = '/api/settings/model-check?target=local';
    const fetcher = mockWorkspace(makeWorkspace(), {
      config: {
        ...settings,
        model_configured: false,
        model_name: '',
        answer_model_configured: true,
        local_answer_model_name: 'Qwen3.5-2B',
      },
      route: (url, init) =>
        url === path && init?.method === 'POST' ? response({ status: 'ok', elapsed_ms: 85 }) : undefined,
    });
    render(<App />);
    const user = userEvent.setup();
    await user.click(await screen.findByRole('button', { name: '设置与备份' }));
    expect(screen.getByText('默认回答模型').nextElementSibling).toHaveTextContent('Qwen3.5-2B');
    expect(screen.queryByText('主模型未配置')).not.toBeInTheDocument();
    expect(fetcher.mock.calls.some(([url]) => url === path)).toBe(false);
    await user.click(screen.getByRole('button', { name: '测试本地模型连接' }));
    expect(await screen.findByRole('status')).toHaveTextContent('Qwen3.5-2B 连接成功');
    expect(fetcher.mock.calls.some(([url]) => url === '/api/settings/model-check')).toBe(false);
  });

  it('labels configured model credentials without claiming a successful connection', async () => {
    mockWorkspace(makeWorkspace());
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByRole('button', { name: '设置与备份' }));
    expect(screen.getByText('主模型已配置')).toBeInTheDocument();
    expect(screen.queryByText('主模型已连接')).not.toBeInTheDocument();
    expect(screen.getByText(/“已配置”不代表连接测试成功/)).toBeInTheDocument();
  });

  it('shows model-assisted answer verification while remaining compatible with older messages', async () => {
    const workspace = makeWorkspace();
    workspace.messages = [
      {
        id: 'old-answer',
        project_id: project.id,
        role: 'assistant',
        content: '旧版回答仍可阅读。',
        citations: [],
        created_at: project.created_at,
      },
      {
        id: 'checked-answer',
        project_id: project.id,
        role: 'assistant',
        content: '当前证据不足。',
        citations: [],
        created_at: project.created_at,
        verification: { status: 'partial', reason: '原文只说明测试集，未说明训练规模。' },
      },
    ];
    mockWorkspace(workspace);
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByRole('button', { name: '历史问答' }));
    expect(screen.getByText('旧版回答仍可阅读。')).toBeInTheDocument();
    expect(screen.getByText('模型核查，需人工复核')).toBeInTheDocument();
    expect(screen.getByText('部分支持')).toBeInTheDocument();
    expect(screen.getByText('原文只说明测试集，未说明训练规模。')).toBeInTheDocument();
  });

  it('keeps saved answers, citations and earlier ungrouped messages in their own conversations', async () => {
    const workspace = makeWorkspace();
    const meta = { project_id: project.id, created_at: project.created_at };
    const quote = '测试集不参与调参。';
    workspace.documents = [
      {
        ...meta,
        id: 'd1',
        title: '评测笔记',
        url: '',
        authors: [],
        year: null,
        kind: 'text',
        content: '划分规则。' + quote,
        metadata: {},
      },
    ];
    workspace.conversations = ['训练方法', '评测方法'].map((title, i) => ({
      id: String(i),
      project_id: project.id,
      title,
      updated_at: project.updated_at,
    }));
    const assistant = { ...meta, role: 'assistant', citations: [] };
    workspace.messages = [
      { ...assistant, id: 'old', content: '早期记录' },
      { ...assistant, id: 'a', conversation_id: '0', content: '训练记录' },
      {
        ...assistant,
        id: 'b',
        conversation_id: '1',
        content: '评测记录 [T1]',
        citations: [{ source_id: 'T1', document_id: 'd1', chunk_id: 'c1', quote, locator: '正文' }],
      },
    ];
    mockWorkspace(workspace);
    render(<App />);
    const user = userEvent.setup();
    const history = () => screen.getByRole('region', { name: '对话记录' });
    await user.click(await screen.findByRole('button', { name: '训练方法' }));
    expect(history()).toHaveTextContent('训练记录');
    expect(history()).not.toHaveTextContent(/早期记录|评测记录/);
    await user.click(screen.getByRole('button', { name: '原有对话' }));
    expect(history()).toHaveTextContent('早期记录');
    expect(history()).not.toHaveTextContent(/训练记录|评测记录/);
    await user.click(screen.getByRole('button', { name: '评测方法' }));
    expect(history()).not.toHaveTextContent(/早期记录|训练记录/);
    await user.click(within(history()).getByRole('button', { name: '核对引用 T1' }));
    const reader = screen.getByRole('dialog', { name: '评测笔记' });
    expect(within(reader).getByText(quote).tagName).toBe('MARK');
  });
});
