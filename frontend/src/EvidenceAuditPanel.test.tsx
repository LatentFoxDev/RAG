import { render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { EvidenceAuditPanel } from './EvidenceAuditPanel';
import { makeWorkspace, response } from './test/workspaceFixtures';
import type { Claim, ClaimEvidenceAudit } from './types';

const workspace = makeWorkspace();
const evidence = { document_id: 'd1', chunk_id: 'c1', quote: '只在数据集 A 上观察到收益', locator: '段落 1' };
const claim: Claim = {
  id: 'claim1',
  project_id: workspace.project.id,
  run_id: 'r1',
  text: '所有数据集均有收益',
  status: 'supported',
  reason: '此前人工确认',
  reviewed_by: 'human',
  evidence: [evidence],
  created_at: workspace.project.created_at,
};
const audit: ClaimEvidenceAudit = {
  id: 'audit1',
  project_id: workspace.project.id,
  claim_id: claim.id,
  claim_text: claim.text,
  claim_fingerprint: 'fixed',
  reviewed_by: 'model',
  status_scope: 'per_evidence',
  model: 'fixture',
  current: true,
  created_at: workspace.project.created_at,
  assessments: [
    {
      evidence_index: 0,
      status: 'partial',
      reason: '原文只涉及一个数据集。',
      evidence,
      source_scope: '仅摘要',
      source_title: '研究原文',
      position_ambiguous: false,
    },
  ],
};
const perform = async (_key: string, task: () => Promise<unknown>) => {
  await task();
  return true;
};

describe('per-evidence model review', () => {
  it('requires a deliberate request, then shows model judgment and the original source', async () => {
    const fetcher = vi.fn(async () => response(audit, 201));
    const openDocument = vi.fn();
    vi.stubGlobal('fetch', fetcher);
    render(
      <EvidenceAuditPanel
        claim={claim}
        projectId={workspace.project.id}
        configured
        busy=""
        perform={perform}
        openDocument={openDocument}
      />,
    );
    const user = userEvent.setup();
    await user.click(screen.getByText('逐条查看模型对证据的复核'));
    expect(fetcher).not.toHaveBeenCalled();
    expect(screen.getByText(/不会修改已有人工审阅/)).toBeInTheDocument();
    expect(screen.getByText(/最多两次并产生费用/)).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: '发起模型复核' }));
    expect(await screen.findByText('原文只涉及一个数据集。')).toBeInTheDocument();
    expect(screen.getByText('部分支持')).toBeInTheDocument();
    expect(screen.getByText(/研究原文 · 仅摘要/)).toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(fetcher).toHaveBeenCalledWith(
      `/api/projects/${workspace.project.id}/claims/${claim.id}/evidence-audits`,
      expect.objectContaining({ method: 'POST' }),
    );
    await user.click(screen.getByRole('button', { name: '查看对应原文' }));
    expect(openDocument).toHaveBeenCalledWith('d1', evidence.quote, evidence.locator, undefined);
    expect(claim.reviewed_by).toBe('human');
  });

  it('shows stale and ambiguous evidence when loading prior reviews without calling the model', async () => {
    const old: ClaimEvidenceAudit = {
      ...audit,
      current: false,
      assessments: [{ ...audit.assessments[0], position_ambiguous: true }],
    };
    const fetcher = vi.fn(async (_input: RequestInfo | URL, _init?: RequestInit) => response([old]));
    vi.stubGlobal('fetch', fetcher);
    render(
      <EvidenceAuditPanel
        claim={claim}
        projectId={workspace.project.id}
        configured={false}
        busy=""
        perform={perform}
        openDocument={vi.fn()}
      />,
    );
    const user = userEvent.setup();
    await user.click(screen.getByText('逐条查看模型对证据的复核'));
    expect(screen.getByRole('button', { name: '发起模型复核' })).toBeDisabled();
    await user.click(screen.getByRole('button', { name: '查看已保存复核' }));
    expect(await screen.findByText('历史复核 · 原文或主张已变')).toBeInTheDocument();
    expect(screen.getByText(/引文在片段中重复/)).toBeInTheDocument();
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(fetcher.mock.calls[0]?.[1]?.method).not.toBe('POST');
  });

  it('does not issue duplicate paid requests on a double click', async () => {
    let resolve!: (value: Response) => void;
    const fetcher = vi.fn(() => new Promise<Response>((done) => (resolve = done)));
    vi.stubGlobal('fetch', fetcher);
    render(
      <EvidenceAuditPanel
        claim={claim}
        projectId={workspace.project.id}
        configured
        busy=""
        perform={perform}
        openDocument={vi.fn()}
      />,
    );
    const user = userEvent.setup();
    await user.click(screen.getByText('逐条查看模型对证据的复核'));
    await user.dblClick(screen.getByRole('button', { name: '发起模型复核' }));
    expect(fetcher).toHaveBeenCalledTimes(1);
    resolve(response(audit, 201));
    await waitFor(() => expect(screen.getByText('模型复核')).toBeInTheDocument());
    expect(
      within(screen.getByText('模型复核').closest('.evidence-audit-record') as HTMLElement).getByText(
        '部分支持',
      ),
    ).toBeInTheDocument();
  });
});
