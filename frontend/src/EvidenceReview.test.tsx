import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import App from './App';
import { makeWorkspace, mockWorkspace, response } from './test/workspaceFixtures';
import type { Claim, ClaimReviewContext, Document, Workspace } from './types';

function fixture(reviewedBy: Claim['reviewed_by'] = 'model', withEvidence = true) {
  const workspace = makeWorkspace();
  const doc: Document = {
    id: 'd1',
    project_id: workspace.project.id,
    title: '研究原文',
    content: '模型只在数据集 A 上观察到收益。',
    kind: 'abstract',
    url: '',
    authors: [],
    year: null,
    metadata: {},
    created_at: workspace.project.created_at,
  };
  workspace.documents = [doc];
  workspace.claims = [
    {
      id: 'c1',
      project_id: workspace.project.id,
      run_id: 'r1',
      text: '该方法在所有数据集上都有收益。',
      status: 'supported',
      reason: '模型认为材料支持这项结论',
      reviewed_by: reviewedBy,
      evidence: withEvidence ? [{ document_id: doc.id, quote: doc.content, locator: '段落 1' }] : [],
      created_at: workspace.project.created_at,
    },
  ];
  return workspace;
}

function reviewContext(workspace: Workspace): ClaimReviewContext {
  const claim = workspace.claims[0];
  const document = workspace.documents[0];
  return {
    claim,
    review_token: 'a'.repeat(64),
    sources: claim.evidence.map((item, evidence_index) => ({
      evidence_index,
      evidence: item,
      title: document.title,
      source_scope: '仅摘要',
      available: true,
      citation_valid: true,
      full_chunk_text: document.content,
      position_ambiguous: false,
    })),
  };
}

describe('explicit human evidence review', () => {
  it('keeps the model judgment separate and requires an explicit human judgment and reason', async () => {
    const workspace = fixture();
    const fetcher = mockWorkspace(workspace, {
      route: (path, init) => {
        if (path === `/api/projects/${workspace.project.id}/claims/c1/review-context`)
          return response(reviewContext(workspace));
        if (path === `/api/projects/${workspace.project.id}/claims/c1` && init?.method === 'PATCH') {
          const body = JSON.parse(String(init.body));
          workspace.claims[0] = { ...workspace.claims[0], ...body, reviewed_by: 'human' };
          return response(workspace.claims[0]);
        }
        return undefined;
      },
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '证据审阅' }));
    await user.click(screen.getByRole('button', { name: '人工审阅' }));
    const modal = await screen.findByRole('dialog', { name: '记录人工审阅' });
    expect(within(modal).getByText(/模型初审：证据支持/)).toBeInTheDocument();
    expect(within(modal).getByText(/研究原文 · 仅摘要/)).toBeInTheDocument();
    expect(within(modal).getByLabelText('证据状态')).toHaveValue('');
    expect(within(modal).getByLabelText('审阅理由')).toHaveValue('');
    expect(within(modal).getByRole('button', { name: '保存审阅' })).toBeDisabled();

    await user.click(within(modal).getByText('查看引用所在完整片段'));
    expect(
      within(modal).getByText('模型只在数据集 A 上观察到收益。', { selector: '.review-source-context' }),
    ).toBeVisible();
    await user.selectOptions(within(modal).getByLabelText('证据状态'), 'partial');
    await user.type(within(modal).getByLabelText('审阅理由'), '原文仅涉及数据集 A，不能推及全部数据集。');
    await user.click(within(modal).getByRole('button', { name: '保存审阅' }));
    await waitFor(() =>
      expect(fetcher).toHaveBeenCalledWith(
        `/api/projects/${workspace.project.id}/claims/c1`,
        expect.objectContaining({
          method: 'PATCH',
          body: JSON.stringify({
            status: 'partial',
            reason: '原文仅涉及数据集 A，不能推及全部数据集。',
            expected_review_token: 'a'.repeat(64),
          }),
        }),
      ),
    );
    expect(await screen.findByText('人工审阅', { selector: '.review-label' })).toBeInTheDocument();
  });

  it('disallows supported or contradicted decisions when there is no locatable evidence', async () => {
    const workspace = fixture('model', false);
    mockWorkspace(workspace, {
      route: (path) =>
        path.endsWith('/claims/c1/review-context') ? response(reviewContext(workspace)) : undefined,
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '证据审阅' }));
    await user.click(screen.getByRole('button', { name: '人工审阅' }));
    const modal = await screen.findByRole('dialog', { name: '记录人工审阅' });
    expect(within(modal).getByText('没有可定位的引文，只能记录证据不足。')).toBeInTheDocument();
    expect(within(modal).getByRole('option', { name: '证据支持' })).toBeDisabled();
    expect(within(modal).getByRole('option', { name: '存在反证' })).toBeDisabled();
    expect(within(modal).getByRole('option', { name: '证据不足' })).toBeEnabled();
  });

  it('preserves an existing human review when it is opened for editing', async () => {
    const workspace = fixture('human');
    mockWorkspace(workspace, {
      route: (path) =>
        path.endsWith('/claims/c1/review-context') ? response(reviewContext(workspace)) : undefined,
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '证据审阅' }));
    await user.click(screen.getByRole('button', { name: '修改审阅' }));
    const modal = await screen.findByRole('dialog', { name: '记录人工审阅' });
    expect(within(modal).getByLabelText('证据状态')).toHaveValue('supported');
    expect(within(modal).getByLabelText('审阅理由')).toHaveValue('模型认为材料支持这项结论');
  });

  it('preserves the human draft when the source snapshot changes during review', async () => {
    const workspace = fixture();
    mockWorkspace(workspace, {
      route: (path, init) => {
        if (path.endsWith('/claims/c1/review-context')) return response(reviewContext(workspace));
        if (path.endsWith('/claims/c1') && init?.method === 'PATCH')
          return response({ detail: '主张或来源已变化，请重新核对后再提交。' }, 409);
        return undefined;
      },
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '证据审阅' }));
    await user.click(screen.getByRole('button', { name: '人工审阅' }));
    const modal = await screen.findByRole('dialog', { name: '记录人工审阅' });
    await user.selectOptions(within(modal).getByLabelText('证据状态'), 'partial');
    await user.type(within(modal).getByLabelText('审阅理由'), '需保留的独立判断');
    await user.click(within(modal).getByRole('button', { name: '保存审阅' }));
    expect(await within(modal).findByRole('alert')).toHaveTextContent('主张或来源已变化');
    expect(within(modal).getByLabelText('证据状态')).toHaveValue('partial');
    expect(within(modal).getByLabelText('审阅理由')).toHaveValue('需保留的独立判断');
  });

  it('shows the fresh server snapshot even when the workspace list is stale', async () => {
    const workspace = fixture();
    const context = reviewContext(workspace);
    context.claim = { ...context.claim, text: '后台更新后的主张' };
    context.sources[0] = { ...context.sources[0], full_chunk_text: '后台更新后的原文上下文' };
    mockWorkspace(workspace, {
      route: (path) => (path.endsWith('/claims/c1/review-context') ? response(context) : undefined),
    });
    render(<App />);
    const user = userEvent.setup();
    await screen.findByRole('region', { name: '检索问答' });
    await user.click(screen.getByText('高级工具', { selector: 'summary' }));
    await user.click(screen.getByRole('button', { name: '证据审阅' }));
    expect(screen.getByText('该方法在所有数据集上都有收益。')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '人工审阅' }));
    const modal = await screen.findByRole('dialog', { name: '记录人工审阅' });
    expect(within(modal).getByText('后台更新后的主张')).toBeInTheDocument();
    await user.click(within(modal).getByText('查看引用所在完整片段'));
    expect(within(modal).getByText('后台更新后的原文上下文')).toBeVisible();
  });
});
