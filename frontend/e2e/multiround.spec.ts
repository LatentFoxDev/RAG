import { test, expect } from '@playwright/test';

test('real API executes and explains an evidence-anchored follow-up with an isolated model provider', async ({
  page,
  request,
}) => {
  test.skip(process.env.RESEARCH_E2E_MULTIR !== '1', 'Runs separately with a loopback-only model fixture.');
  const created = await request.post('/api/projects', {
    data: { title: '多轮检索浏览器验证', question: 'RiverModel 使用什么基准？' },
  });
  expect(created.ok()).toBeTruthy();
  const project = await created.json();
  for (const [title, content] of [
    ['检索来源 1', 'RiverModel uses Lumen.'],
    ['检索来源 2', 'Lumen is evaluated on GraniteBench.'],
  ]) {
    const response = await request.post(`/api/projects/${project.id}/documents`, {
      data: { title, content },
    });
    expect(response.status()).toBe(201);
  }
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), project.id);
  await page.goto('/');
  await page.getByRole('button', { name: '检索问答', exact: true }).click();
  await page.getByLabel('更多工具', { exact: true }).click();
  await page.getByText('运行说明', { exact: true }).click();
  await expect(page.getByText(/将问题和少量候选原文发送给已配置的主模型/)).toBeVisible();
  await page.getByLabel('检索问题').fill('RiverModel');
  const pending = page.waitForResponse((response) => response.url().endsWith('/retrieve/unified'));
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  const response = await pending;
  expect(response.ok()).toBeTruthy();
  const value = await response.json();
  expect(value.trace.multi_round.stop_reason).toBe('model_judged_covered');
  expect(value.trace.multi_round.model_attempts).toBe(3);
  await page
    .locator('summary')
    .filter({ hasText: /^检索详情/ })
    .click();
  await page.getByText('查看检索过程 · 2 轮').click();
  await expect(page.getByText(/Lumen evaluation benchmark/)).toBeVisible();
  await expect(page.getByText(/模型判断与复核均认为/)).toBeVisible();
  await expect(page.getByText(/原文可以定位，不代表它一定支持模型判断/)).toBeVisible();
  await page
    .locator('summary')
    .filter({ hasText: /^查看 \d+ 条证据/ })
    .click();
  await expect(page.getByText('Lumen is evaluated on GraniteBench.', { exact: true })).toBeVisible();
  await page.screenshot({ path: 'artifacts/screenshots/multiround-desktop.png', fullPage: true });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.screenshot({ path: 'artifacts/screenshots/multiround-mobile.png', fullPage: true });
});
