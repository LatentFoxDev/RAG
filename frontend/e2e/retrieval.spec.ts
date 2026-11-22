import { test, expect } from '@playwright/test';

test('real API retrieval diagnostics: filters, provenance and missing embedding error', async ({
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
      title: `E2E 检索诊断 ${Date.now()}`,
      question: '检查资料筛选与排序分数',
      scope: '隔离测试资料',
    },
  });
  expect(created.ok()).toBeTruthy();
  const project = await created.json();
  const quote = '固定测试集比较检索方法，当前记录只用于浏览器验证。';
  for (const [title, year, content] of [
    ['2024 检索记录', 2024, quote],
    ['未知年份记录', null, '另一个检索实验没有记录年份，不应进入指定年份的结果。'],
  ] as const) {
    const imported = await request.post(`/api/projects/${project.id}/documents`, {
      headers,
      data: { title, year, content, kind: 'text' },
    });
    expect(imported.ok()).toBeTruthy();
  }
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), project.id);
  const actionRequests: string[] = [];
  page.on('request', (req) => {
    if (req.method() === 'POST' && req.url().includes('/api/')) actionRequests.push(req.url());
  });
  await page.goto('/');
  await page.getByRole('button', { name: '检索问答', exact: true }).click();
  await page.getByLabel('更多工具', { exact: true }).click();
  await page.getByRole('button', { name: '打开高级检索诊断' }).click();
  await expect(page.getByLabel('检索诊断', { exact: true })).toBeChecked();
  await expect(page.getByLabel('检索方式', { exact: true })).toBeVisible();
  await expect(page.getByLabel('本地检索关键词')).toBeVisible();
  expect(actionRequests).toEqual([]);
  await page.getByLabel('起始年份', { exact: true }).fill('2024');
  await page.getByLabel('截止年份', { exact: true }).fill('2024');
  await page.getByText('文献范围：全部课题资料', { exact: true }).click();
  await page.getByLabel('检索文献 2024 检索记录', { exact: true }).check();
  await page.getByLabel('检索文献 未知年份记录', { exact: true }).check();
  await page.getByLabel('本地检索关键词').fill('检索方法');
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  const diagnostic = page.getByRole('region', { name: '本次检索诊断', exact: true });
  await expect(diagnostic).toContainText('年份未知的资料已被年份筛选排除。');
  await expect(diagnostic).toContainText('未应用配置的学习排序器或 CrossEncoder');
  const result = page.getByRole('button', { name: /相关片段 1/ });
  await expect(result).toContainText('2024 检索记录');
  await expect(result).toContainText('BM25 排名');
  await expect(page.getByRole('button', { name: /相关片段 2/ })).toHaveCount(0);
  await result.click();
  await expect(page.locator('dialog mark')).toHaveText(quote);
  await page.getByRole('button', { name: '关闭弹窗' }).click();
  await page.screenshot({
    path: 'artifacts/screenshots/retrieval-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.screenshot({
    path: 'artifacts/screenshots/retrieval-mobile.png',
    fullPage: true,
    animations: 'disabled',
  });
  await page.getByLabel('检索方式', { exact: true }).selectOption('rrf');
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  await expect(page.getByRole('alert')).toContainText('未执行词面替代');
  await expect(page.getByLabel('检索方式', { exact: true })).toHaveValue('rrf');
  await expect(page.getByLabel('本地检索关键词')).toHaveValue('检索方法');
  await expect(diagnostic).toHaveCount(0);
  await expect(page.getByRole('button', { name: /相关片段 1/ })).toHaveCount(0);
});
