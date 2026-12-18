import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

test('real GPU multi-vector indexing and retrieval from the browser', async ({ page, request }) => {
  test.skip(process.env.RESEARCH_E2E_GPU !== '1', 'GPU model check is opt-in and uses isolated data.');
  test.setTimeout(180_000);
  const token = process.env.E2E_API_TOKEN;
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  if (token)
    await page.addInitScript((value) => sessionStorage.setItem('research-agent-access-token', value), token);
  const created = await request.post('/api/projects', {
    headers,
    data: { title: 'GPU 图文浏览器验证', question: '查找模型实验页面' },
  });
  expect(created.ok()).toBeTruthy();
  const project = await created.json();
  const pdf = readFileSync(resolve('e2e/fixtures/multimodal-page.pdf'));
  const uploaded = await request.post(`/api/projects/${project.id}/documents/upload`, {
    headers,
    multipart: { file: { name: 'fixture.pdf', mimeType: 'application/pdf', buffer: pdf } },
  });
  expect(uploaded.status()).toBe(201);
  const source = await uploaded.json();
  const referenceImage = await request.get(
    `/api/projects/${project.id}/documents/${source.id}/pages/1/image`,
    { headers },
  );
  expect(referenceImage.ok()).toBeTruthy();
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), project.id);
  await page.goto('/');
  await page.getByRole('button', { name: '检索问答', exact: true }).click();
  await page.getByLabel('检索问题').fill('vector retrieval benchmark');
  const imageQuery = process.env.VITE_IMAGE_QUERY === '1';
  if (imageQuery) {
    await page.getByLabel('检索图片').setInputFiles({
      name: 'query.png',
      mimeType: 'image/png',
      buffer: await referenceImage.body(),
    });
  } else {
    await expect(page.getByLabel('检索图片')).toHaveCount(0);
  }
  const retrieval = page.waitForResponse((response) => response.url().endsWith('/retrieve/unified'), {
    timeout: 180_000,
  });
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  const response = await retrieval;
  expect(response.ok()).toBeTruthy();
  const value = await response.json();
  expect(value.trace.visual_used).toBe(true);
  expect(value.trace.indexed_now.visual).toBe(1);
  expect(value.trace.indexed_now.image).toBe(imageQuery ? 1 : 0);
  expect(value.trace.image_used).toBe(imageQuery);
  expect(value.results[0].ranks.visual).toBe(1);
  if (imageQuery) expect(value.results[0].ranks.image).toBe(1);
  await page
    .locator('summary')
    .filter({ hasText: /^检索详情/ })
    .click();
  await page
    .locator('summary')
    .filter({ hasText: /^查看 \d+ 条证据/ })
    .click();
  if (process.env.RESEARCH_E2E_QWEN_URL) {
    expect(value.trace.multimodal_rerank.status).toBe('completed');
    expect(value.trace.multimodal_rerank_remote).toBe(true);
    expect(value.trace.multimodal_rerank.model).toContain(
      process.env.RESEARCH_E2E_QWEN_EXPECTED || 'Qwen3-VL-Reranker',
    );
    await expect(page.getByText(/已对 .* 条候选进行多模态重排/)).toContainText('远程服务');
    await page.getByText('查看命中来源').first().click();
    await expect(page.getByText(/重排前融合排名：第/).first()).toBeVisible();
  }
  if (process.env.RESEARCH_E2E_LOCAL_QWEN_2B === '1') {
    expect(value.trace.multimodal_rerank.status).toBe('completed');
    expect(value.trace.multimodal_rerank_remote).toBe(false);
    expect(value.trace.multimodal_rerank.model).toContain('Qwen3-VL-Reranker-2B');
    await expect(page.getByText(/已对 .* 条候选进行多模态重排/)).toContainText('2B');
  }
  await page.getByText('查看论文原页', { exact: true }).first().click();
  await expect(page.getByRole('img', { name: 'Multimodal E2E Fixture第 1 页原图' })).toBeVisible();
});
