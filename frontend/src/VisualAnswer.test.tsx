import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { expect, it, vi } from 'vitest';
import { ChatView } from './ResearchViews';
import { makeWorkspace, project, settings } from './test/workspaceFixtures';

it('shows visual evidence separately and loads the exact referenced page version', async () => {
  const workspace = makeWorkspace();
  workspace.messages = [
    {
      id: 'm1',
      project_id: project.id,
      role: 'assistant',
      content: '图中为 A。 [P1]',
      citations: [],
      verification: { status: 'partial', reason: '一项结论未通过检查。' },
      created_at: project.created_at,
      visual_references: [
        {
          source_id: 'P1',
          document_id: 'd1',
          page_number: 7,
          title: '论文',
          locator: '第 7 页',
          pdf_sha256: 'pdfhash',
          image_sha256: 'imagehash',
        },
      ],
      answer_trace: {
        image_count: 1,
        model: 'deepseek-flash',
        retrieval: { visual_used: false, warnings: ['视觉检索未启用'] },
      },
    },
  ];
  const fetcher = vi.fn(async () => new Response(new Blob(['png'], { type: 'image/png' }), { status: 200 }));
  vi.stubGlobal('fetch', fetcher);
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: () => 'blob:page', revokeObjectURL: () => {} }));
  render(
    <ChatView
      workspace={workspace}
      settings={{ ...settings, visual_answer_configured: true }}
      busy=""
      perform={async () => true}
      refresh={async () => {}}
      navigate={() => {}}
      requestNavigation={() => {}}
      registerUnsavedChanges={() => () => {}}
      openDocument={() => {}}
    />,
  );
  expect(screen.getByText(/发送了 1 张论文原页/)).toBeVisible();
  expect(screen.getByText(/提问会将相关原页和文字发送给 DeepSeek/)).toBeVisible();
  expect(screen.getByText('视觉检索未启用')).toBeVisible();
  expect(screen.getByText('视觉依据 · 原页定位，不代表内容已核实')).toBeVisible();
  await userEvent.click(screen.getByText('[P1] 论文 · 第 7 页'));
  await waitFor(() =>
    expect(fetcher).toHaveBeenCalledWith(
      `/api/projects/${project.id}/documents/d1/pages/7/image?pdf_sha256=pdfhash&image_sha256=imagehash`,
      expect.anything(),
    ),
  );
  expect(await screen.findByRole('link', { name: '放大查看论文第 7 页' })).toHaveAttribute(
    'href',
    'blob:page',
  );
});
