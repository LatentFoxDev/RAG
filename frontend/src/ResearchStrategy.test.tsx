import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import App from './App';
import { makeWorkspace, mockWorkspace, response } from './test/workspaceFixtures';
import type { FollowupStrategy, Run } from './types';

describe('research follow-up strategies', () => {
  it.each([
    ['gap_driven', '发现缺口时补检'],
    ['query_driven', '按模型建议补检'],
    ['never', '不补检'],
  ] as [FollowupStrategy, string][])('submits and shows %s', async (strategy, label) => {
    const workspace = makeWorkspace();
    const fetcher = mockWorkspace(workspace, {
      route: (path, init) => {
        if (path === `/api/projects/${workspace.project.id}/runs` && init?.method === 'POST') {
          const body = JSON.parse(String(init.body));
          const run: Run = {
            id: 'r1',
            project_id: workspace.project.id,
            question: body.question,
            mode: 'research',
            followup_strategy: body.followup_strategy,
            status: 'queued',
            stage: 'queued',
            model_calls: 0,
            tokens_used: 0,
            error: '',
            created_at: workspace.project.created_at,
            updated_at: workspace.project.updated_at,
            plan: [],
            events: [],
            report_id: null,
          };
          workspace.runs = [run];
          return response(run, 202);
        }
        return undefined;
      },
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '调研任务' }));
    await user.click(screen.getByRole('button', { name: '新建调研' }));
    const modal = screen.getByRole('dialog', { name: '规划新一轮调研' });
    const selector = within(modal).getByLabelText(/补充检索策略/);
    expect(selector).toHaveValue('gap_driven');
    await user.selectOptions(selector, strategy);
    await user.click(within(modal).getByRole('button', { name: '启动调研' }));
    await waitFor(() =>
      expect(fetcher).toHaveBeenCalledWith(
        `/api/projects/${workspace.project.id}/runs`,
        expect.objectContaining({
          method: 'POST',
          body: expect.stringContaining(`"followup_strategy":"${strategy}"`),
        }),
      ),
    );
    expect(await screen.findByText(new RegExp(`补检策略：${label}`))).toBeInTheDocument();
  });

  it('submits a multi-round limit and shows why a completed run stopped', async () => {
    const workspace = makeWorkspace();
    const fetcher = mockWorkspace(workspace, {
      route: (path, init) => {
        if (path === `/api/projects/${workspace.project.id}/runs` && init?.method === 'POST') {
          const body = JSON.parse(String(init.body));
          const run: Run = {
            id: 'r2',
            project_id: workspace.project.id,
            question: body.question,
            mode: 'research',
            followup_strategy: body.followup_strategy,
            max_followups: body.max_followups,
            followup_decisions: [
              {
                id: 'decision-1',
                round: 2,
                action: 'verify',
                reason: 'no_new_evidence',
                gap_count: 2,
                remaining_model_calls: 7,
                new_evidence_count: 0,
              },
            ],
            status: 'completed',
            stage: 'completed',
            model_calls: 5,
            tokens_used: 0,
            error: '',
            created_at: workspace.project.created_at,
            updated_at: workspace.project.updated_at,
            plan: [],
            events: [],
            report_id: null,
          };
          workspace.runs = [run];
          return response(run, 202);
        }
        return undefined;
      },
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '调研任务' }));
    await user.click(screen.getByRole('button', { name: '新建调研' }));
    const modal = screen.getByRole('dialog', { name: '规划新一轮调研' });
    expect(within(modal).getByLabelText(/最多补检次数/)).toHaveValue('1');
    await user.selectOptions(within(modal).getByLabelText(/最多补检次数/), '3');
    await user.click(within(modal).getByRole('button', { name: '启动调研' }));
    await waitFor(() =>
      expect(fetcher).toHaveBeenCalledWith(
        `/api/projects/${workspace.project.id}/runs`,
        expect.objectContaining({ method: 'POST', body: expect.stringContaining('"max_followups":3') }),
      ),
    );
    expect(await screen.findByText(/最多补检 3 次/)).toBeInTheDocument();
    expect(screen.getByText(/上一轮补检没有找到新的资料片段/)).toBeInTheDocument();
    expect(screen.getByText(/新增资料片段：0 个/)).toBeInTheDocument();
  });
});
