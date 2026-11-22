import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

test('real GPU visual retrieval is reused during an automatic follow-up', async ({ page, request }) => {
  test.skip(
    process.env.RESEARCH_E2E_MULTIR !== '1' || process.env.RESEARCH_E2E_GPU !== '1',
    'Runs separately with a GPU and a loopback-only model fixture.',
  );
  test.setTimeout(180_000);
  const created = await request.post('/api/projects', {
    data: { title: '多轮 GPU 浏览器验证', question: 'RiverModel 使用什么基准？' },
  });
  expect(created.ok()).toBeTruthy();
  const project = await created.json();
  const pdf = readFileSync(resolve('e2e/fixtures/multiround-pages.pdf'));
  const uploaded = await request.post(`/api/projects/${project.id}/documents/upload`, {
    multipart: { file: { name: 'fixture.pdf', mimeType: 'application/pdf', buffer: pdf } },
  });
  expect(uploaded.status()).toBe(201);
  const source = await uploaded.json();
  const pageImage = await request.get(`/api/projects/${project.id}/documents/${source.id}/pages/1/image`);
  expect(pageImage.ok()).toBeTruthy();
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), project.id);
  await page.goto('/');
  await page.getByRole('button', { name: '检索问答', exact: true }).click();
  await page.getByLabel('检索问题').fill('RiverModel');
  await page.getByLabel('检索图片').setInputFiles({
    name: 'query.png',
    mimeType: 'image/png',
    buffer: await pageImage.body(),
  });
  const pending = page.waitForResponse((response) => response.url().endsWith('/retrieve/unified'));
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  const response = await pending;
  expect(response.ok()).toBeTruthy();
  const value = await response.json();
  expect(value.trace.visual_used).toBe(true);
  expect(value.trace.image_used).toBe(true);
  expect(value.trace.indexed_now).toEqual({ visual: 2, image: 2 });
  expect(value.trace.multi_round.rounds).toHaveLength(2);
  expect(value.trace.multi_round.rounds[1].query).toBe('Lumen evaluation benchmark');
  await page
    .locator('summary')
    .filter({ hasText: /^检索详情/ })
    .click();
  await page.getByText('查看检索过程 · 2 轮').click();
  await expect(page.getByText(/Lumen evaluation benchmark/)).toBeVisible();
  await page
    .locator('summary')
    .filter({ hasText: /^查看 \d+ 条证据/ })
    .click();
  await page.getByText('查看论文原页', { exact: true }).first().click();
  await expect(page.getByRole('img', { name: 'Multiround GPU Fixture第 1 页原图' })).toBeVisible();
});
