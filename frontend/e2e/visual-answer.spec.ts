import { test, expect } from '@playwright/test';

test('visual answer displays an inspectable version-checked page reference', async ({ page }) => {
  const project = {
    id: 'visual-p',
    title: '视觉问答测试',
    question: '图片显示什么？',
    scope: '',
    archived: false,
    created_at: '2026-11-04T00:00:00Z',
    updated_at: '2026-11-04T00:00:00Z',
  };
  const messages: object[] = [];
  const workspace = {
    project,
    documents: [],
    claims: [],
    memories: [],
    reports: [],
    runs: [],
    experiments: [],
    comparisons: [],
    messages,
  };
  const visual = {
    source_id: 'P1',
    document_id: 'd1',
    page_number: 7,
    title: '实验论文',
    locator: '第 7 页',
    pdf_sha256: 'a'.repeat(64),
    image_sha256: 'b'.repeat(64),
  };
  await page.route('**/api/settings', (route) =>
    route.fulfill({
      json: {
        model_configured: true,
        visual_answer_configured: true,
        model_name: 'deepseek-flash',
        model_base_url: 'https://api.deepseek.com/v1',
        search_provider: 'fixture',
        search_configured: true,
        ranker_loaded: false,
        api_token_required: false,
        capabilities: {},
      },
    }),
  );
  await page.route('**/api/projects', (route) => route.fulfill({ json: [project] }));
  await page.route('**/api/projects/visual-p/workspace', (route) => route.fulfill({ json: workspace }));
  await page.route('**/api/projects/visual-p/chat', async (route) => {
    expect(route.request().postDataJSON()).toEqual({ message: '哪种情绪的比例最高？' });
    messages.push({
      id: 'u',
      role: 'user',
      content: '哪种情绪的比例最高？',
      citations: [],
      created_at: project.created_at,
    });
    messages.push({
      id: 'a',
      role: 'assistant',
      content: 'grateful 最高。 [P1]',
      citations: [],
      visual_references: [visual],
      verification: { status: 'supported', reason: '模型判断有依据。' },
      answer_trace: {
        image_count: 1,
        model: 'deepseek-flash',
        retrieval: { visual_used: true, warnings: [] },
      },
      created_at: project.created_at,
    });
    await route.fulfill({ json: { answer: 'grateful 最高。 [P1]' } });
  });
  let imageRequest = '';
  await page.route('**/api/projects/visual-p/documents/d1/pages/7/image?*', async (route) => {
    imageRequest = route.request().url();
    const pixel = Buffer.from(
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/a2kAAAAASUVORK5CYII=',
      'base64',
    );
    await route.fulfill({ status: 200, contentType: 'image/png', body: pixel });
  });
  await page.goto('/');
  await expect(page.getByLabel('选择课题').locator('option:checked')).toHaveText(project.title);
  await page.getByRole('button', { name: '检索问答', exact: true }).click();
  await page.getByRole('button', { name: '历史问答', exact: true }).click();
  await page.getByLabel('课题问题').fill('哪种情绪的比例最高？');
  await page.getByRole('button', { name: '发送问题' }).click();
  await expect(page.getByText('grateful 最高。 [P1]')).toBeVisible();
  await expect(
    page.getByText('本次向 deepseek-flash 发送了 1 张论文原页。已使用页面视觉检索。'),
  ).toBeVisible();
  await page.getByText('[P1] 实验论文 · 第 7 页').click();
  await expect(page.getByRole('link', { name: '放大查看实验论文第 7 页' })).toBeVisible();
  expect(imageRequest).toContain(`pdf_sha256=${'a'.repeat(64)}`);
  expect(imageRequest).toContain(`image_sha256=${'b'.repeat(64)}`);
});
