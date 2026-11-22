import { test, expect } from '@playwright/test';
import { openAdvancedTool } from './helpers/navigation';

test('mocked comparison response: real stored sources, cell evidence and mobile table', async ({
  page,
  request,
}) => {
  const token = process.env.E2E_API_TOKEN;
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  if (token)
    await page.addInitScript((value) => sessionStorage.setItem('research-agent-access-token', value), token);
  const created = await request.post('/api/projects', {
    headers,
    data: {
      title: `E2E 论文比较 ${Date.now()}`,
      question: '对比检索方法的实验条件',
      scope: '浏览器测试资料，不是研究结果',
    },
  });
  expect(created.ok()).toBeTruthy();
  const project = await created.json();
  const documents = [];
  for (const index of [1, 2]) {
    const imported = await request.post(`/api/projects/${project.id}/documents`, {
      headers,
      data: {
        title: `E2E 比较资料 ${index}`,
        kind: 'text',
        content: `这是第 ${index} 份浏览器测试资料。对照方法采用相同测试集，未提供训练规模。不能据此判断真实研究效果。`,
      },
    });
    expect(imported.ok()).toBeTruthy();
    documents.push(await imported.json());
  }
  // Only the browser-facing model result is stubbed; documents and source reading use the isolated real API.
  await page.route('**/api/settings', async (route) => {
    const original = await route.fetch();
    await route.fulfill({ response: original, json: { ...(await original.json()), model_configured: true } });
  });
  await page.route(`**/api/projects/${project.id}/compare`, async (route) => {
    expect(route.request().postDataJSON().document_ids).toEqual(documents.map((doc) => doc.id));
    await route.fulfill({
      status: 201,
      json: {
        id: 'browser-fixture',
        project_id: project.id,
        created_at: new Date().toISOString(),
        question: '浏览器交互测试比较',
        fields: ['method'],
        documents: documents.map((doc) => ({
          id: doc.id,
          title: doc.title,
          kind: 'text',
          source_scope: '浏览器测试文本',
          sha256: 'fixture',
          provided_chunks: 1,
          total_chunks: 1,
          truncated: false,
        })),
        cells: documents.map((doc) => ({
          document_id: doc.id,
          field: 'method',
          status: 'reported',
          value: '对照方法使用相同测试集。',
          conditions: '未提供训练规模；不能推广到真实研究效果。',
          reason: '确定性的浏览器测试响应。',
          citations: [
            {
              document_id: doc.id,
              chunk_id: 'fixture',
              quote: '对照方法采用相同测试集，未提供训练规模。',
              locator: '段落 1',
            },
          ],
        })),
        differences: [],
        warnings: ['本结果仅用于浏览器交互测试，不是模型效果评测。'],
        usage: { model_calls: 0, tokens_used: 0 },
      },
    });
  });
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), project.id);
  await page.goto('/');
  await openAdvancedTool(page, '论文对比');
  await page.getByLabel('选择资料 E2E 比较资料 1').check();
  await expect(page.getByRole('button', { name: '生成并保存对比' })).toBeDisabled();
  await page.getByLabel('选择资料 E2E 比较资料 2').check();
  await page.getByRole('button', { name: '生成并保存对比' }).click();
  await expect(page.getByRole('region', { name: '论文比较结果', exact: true })).toBeVisible();
  await page.getByRole('button', { name: 'E2E 比较资料 1 方法 查看引文 1' }).click();
  await expect(page.locator('dialog mark')).toHaveText('对照方法采用相同测试集，未提供训练规模。');
  await page.getByRole('button', { name: '关闭弹窗' }).click();
  await expect(page.getByRole('button', { name: 'E2E 比较资料 1 方法 查看引文 1' })).toBeFocused();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/comparison-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await expect(page.getByRole('region', { name: '可横向滚动的论文对比表' })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/comparison-mobile.png',
    fullPage: true,
    animations: 'disabled',
  });
});
