import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import App from './App';
import { makeWorkspace, mockWorkspace, project, response } from './test/workspaceFixtures';

function reportsWorkspace() {
  const workspace = makeWorkspace();
  workspace.reports = [1, 2].map((version) => ({
    id: `report-${version}`,
    project_id: project.id,
    run_id: 'run-1',
    title: `阶段小结 ${version}`,
    body: `已保存正文 ${version}`,
    version,
    created_at: project.created_at,
    metadata: {},
  }));
  return workspace;
}
async function editReport() {
  const user = userEvent.setup();
  render(<App />);
  await screen.findByRole('region', { name: '检索问答' });
  await user.click(screen.getByText('高级工具', { selector: 'summary' }));
  await user.click(screen.getByRole('button', { name: '研究报告' }));
  await user.click(screen.getByRole('button', { name: '编辑' }));
  await user.type(screen.getByLabelText('正文（Markdown）'), '，尚未保存的新结论');
  return user;
}

describe('report draft protection', () => {
  it('keeps a draft when cancelling navigation and only leaves after explicit discard', async () => {
    mockWorkspace(reportsWorkspace());
    const user = await editReport();
    await user.click(screen.getByRole('button', { name: '资料库' }));
    let dialog = screen.getByRole('dialog', { name: '报告还有未保存修改' });
    await user.click(within(dialog).getByRole('button', { name: '继续编辑' }));
    expect(screen.getByLabelText('正文（Markdown）')).toHaveValue('已保存正文 2，尚未保存的新结论');
    const closing = new Event('beforeunload', { cancelable: true });
    window.dispatchEvent(closing);
    expect(closing.defaultPrevented).toBe(true);
    await user.click(screen.getByRole('button', { name: '资料库' }));
    dialog = screen.getByRole('dialog', { name: '报告还有未保存修改' });
    await user.click(within(dialog).getByRole('button', { name: '丢弃修改并继续' }));
    expect(screen.getByRole('heading', { name: '资料库' })).toBeInTheDocument();
    const afterLeaving = new Event('beforeunload', { cancelable: true });
    window.dispatchEvent(afterLeaving);
    expect(afterLeaving.defaultPrevented).toBe(false);
  });

  it('guards report version, project switching and creating another project', async () => {
    const other = makeWorkspace({ ...project, id: 'p-other', title: '第二个课题' });
    const fetcher = mockWorkspace(reportsWorkspace(), { extra: [other] });
    const user = await editReport();
    await user.click(screen.getByRole('button', { name: /阶段小结 1/ }));
    await user.click(screen.getByRole('button', { name: '继续编辑' }));
    expect(screen.getByLabelText('报告标题')).toHaveValue('阶段小结 2');
    await user.selectOptions(screen.getByLabelText('选择课题'), 'p-other');
    await user.click(screen.getByRole('button', { name: '继续编辑' }));
    expect(screen.getByLabelText('选择课题')).toHaveValue(project.id);
    expect(fetcher).not.toHaveBeenCalledWith('/api/projects/p-other/workspace', expect.anything());
    await user.click(screen.getByRole('button', { name: '新建课题' }));
    await user.click(screen.getByRole('button', { name: '继续编辑' }));
    expect(screen.queryByRole('dialog', { name: '创建研究课题' })).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /阶段小结 1/ }));
    await user.click(screen.getByRole('button', { name: '丢弃修改并继续' }));
    expect(screen.getByText('已保存正文 1')).toBeInTheDocument();
  });

  it('preserves edits after a failed save and clears the guard after a successful version save', async () => {
    const workspace = reportsWorkspace();
    let failing = true;
    mockWorkspace(workspace, {
      route: (path, init) => {
        if (path !== `/api/projects/${project.id}/reports/report-2` || init?.method !== 'PATCH') return;
        if (failing) return response({ detail: '保存暂不可用' }, 503);
        const saved = {
          ...workspace.reports[1],
          ...JSON.parse(String(init.body)),
          id: 'report-3',
          version: 3,
        };
        workspace.reports.push(saved);
        return response(saved);
      },
    });
    const user = await editReport();
    await user.click(screen.getByRole('button', { name: '保存新版本' }));
    expect(await screen.findByRole('alert')).toHaveTextContent('保存暂不可用');
    expect(screen.getByLabelText('正文（Markdown）')).toHaveValue('已保存正文 2，尚未保存的新结论');
    failing = false;
    await user.click(screen.getByRole('button', { name: '保存新版本' }));
    await waitFor(() => expect(screen.getByRole('button', { name: '保存新版本' })).toBeDisabled());
    await user.click(screen.getByRole('button', { name: '资料库' }));
    expect(screen.queryByRole('dialog')).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: '资料库' })).toBeInTheDocument();
  });

  it('blocks export, further edits and duplicate saves until the pending version is saved', async () => {
    const workspace = reportsWorkspace();
    let finishSave!: () => void;
    const pendingSave = new Promise<void>((resolve) => {
      finishSave = resolve;
    });
    let saveCount = 0;
    let exportCount = 0;
    mockWorkspace(workspace, {
      route: async (path, init) => {
        if (path.includes('/export')) {
          exportCount++;
          return response({});
        }
        if (path !== `/api/projects/${project.id}/reports/report-2` || init?.method !== 'PATCH') return;
        saveCount++;
        await pendingSave;
        const saved = {
          ...workspace.reports[1],
          ...JSON.parse(String(init.body)),
          id: 'report-3',
          version: 3,
        };
        workspace.reports.push(saved);
        return response(saved);
      },
    });
    const user = await editReport();
    const save = screen.getByRole('button', { name: '保存新版本' });
    const exporting = screen.getByRole('button', { name: '导出已保存版本' });
    await user.click(save);
    await waitFor(() => expect(saveCount).toBe(1));
    expect(exporting).toBeDisabled();
    expect(save).toBeDisabled();
    expect(screen.getByLabelText('导出报告格式')).toBeDisabled();
    expect(screen.getByLabelText('报告标题')).toBeDisabled();
    expect(screen.getByLabelText('正文（Markdown）')).toBeDisabled();
    await user.click(exporting);
    await user.click(save);
    await user.type(screen.getByLabelText('正文（Markdown）'), '不应插入保存中的草稿');
    expect(exportCount).toBe(0);
    expect(saveCount).toBe(1);
    await act(async () => {
      finishSave();
    });
    await waitFor(() => expect(screen.queryByLabelText('正文（Markdown）')).not.toBeInTheDocument());
    expect(screen.getByText('已保存正文 2，尚未保存的新结论')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '导出已保存版本' })).toBeEnabled();
  });

  it('keeps the editor locked if an earlier export finishes during saving and unlocks after save failure', async () => {
    let finishExport!: () => void;
    let finishSave!: () => void;
    const pendingExport = new Promise<void>((resolve) => {
      finishExport = resolve;
    });
    const pendingSave = new Promise<void>((resolve) => {
      finishSave = resolve;
    });
    mockWorkspace(reportsWorkspace(), {
      route: async (path, init) => {
        if (path.includes('/export')) {
          await pendingExport;
          return response({ detail: '导出暂不可用' }, 503);
        }
        if (path.endsWith('/reports/report-2') && init?.method === 'PATCH') {
          await pendingSave;
          return response({ detail: '保存暂不可用' }, 503);
        }
      },
    });
    const user = await editReport();
    await user.click(screen.getByRole('button', { name: '导出已保存版本' }));
    await user.click(screen.getByRole('button', { name: '保存新版本' }));
    await act(async () => {
      finishExport();
    });
    expect(await screen.findByRole('alert')).toHaveTextContent('导出暂不可用');
    expect(screen.getByLabelText('正文（Markdown）')).toBeDisabled();
    expect(screen.getByRole('button', { name: '导出已保存版本' })).toBeDisabled();
    expect(screen.getByRole('button', { name: '保存新版本' })).toBeDisabled();
    await act(async () => {
      finishSave();
    });
    await waitFor(() => expect(screen.getByRole('alert')).toHaveTextContent('保存暂不可用'));
    expect(screen.getByLabelText('正文（Markdown）')).toBeEnabled();
    expect(screen.getByLabelText('正文（Markdown）')).toHaveValue('已保存正文 2，尚未保存的新结论');
    expect(screen.getByRole('button', { name: '保存新版本' })).toBeEnabled();
  });

  it('labels configured model credentials without claiming a successful connection', async () => {
    mockWorkspace(makeWorkspace());
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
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
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '检索问答' }));
    await user.click(screen.getByRole('button', { name: '历史问答' }));
    expect(screen.getByText('旧版回答仍可阅读。')).toBeInTheDocument();
    expect(screen.getByText('模型核查，需人工复核')).toBeInTheDocument();
    expect(screen.getByText('部分支持')).toBeInTheDocument();
    expect(screen.getByText('原文只说明测试集，未说明训练规模。')).toBeInTheDocument();
  });
});
