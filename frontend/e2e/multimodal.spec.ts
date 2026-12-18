import { test, expect } from '@playwright/test';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

test('real PDF upload, page text retrieval and authenticated original page preview', async ({
  page,
  request,
}) => {
  const token = process.env.E2E_API_TOKEN;
  const headers = token ? { Authorization: `Bearer ${token}` } : {};
  if (token)
    await page.addInitScript((value) => sessionStorage.setItem('research-agent-access-token', value), token);
  const created = await request.post('/api/projects', {
    headers,
    data: { title: '图文检索浏览器验证', question: '查找实验页面' },
  });
  expect(created.ok()).toBeTruthy();
  const project = await created.json();
  const pdf = readFileSync(resolve('e2e/fixtures/multimodal-page.pdf'));
  const upload = await request.post(`/api/projects/${project.id}/documents/upload`, {
    headers,
    multipart: { file: { name: 'fixture.pdf', mimeType: 'application/pdf', buffer: pdf } },
  });
  expect(upload.status()).toBe(201);
  const source = await upload.json();
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), project.id);
  await page.goto('/');
  await page.getByRole('button', { name: '检索问答', exact: true }).click();
  await expect(page.getByLabel('检索方式')).toHaveCount(0);
  await page.getByLabel('检索问题').fill('retrieval benchmark');
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  await page
    .locator('summary')
    .filter({ hasText: /^检索详情/ })
    .click();
  await expect(page.getByText(/文档视觉模型未启用/)).toBeVisible();
  await page
    .locator('summary')
    .filter({ hasText: /^查看 \d+ 条证据/ })
    .click();
  const evidence = page.getByRole('article');
  await expect(evidence.getByText('Vector retrieval benchmark alpha')).toBeVisible();
  await evidence.getByRole('button', { name: '查看论文原页', exact: true }).click();
  const dialog = page.getByRole('dialog', { name: 'Multimodal E2E Fixture' });
  const preview = dialog.getByRole('img', { name: 'Multimodal E2E Fixture第 1 页原图' });
  await expect(preview).toBeVisible();
  expect(await preview.evaluate((node: HTMLImageElement) => node.naturalWidth)).toBeGreaterThan(0);
  const image = await request.get(`/api/projects/${project.id}/documents/${source.id}/pages/1/image`, {
    headers,
  });
  expect(image.headers()['content-type']).toContain('image/png');
  const backup = await request.get(`/api/projects/${project.id}/export`, { headers });
  const original = (await backup.json()).pdf_originals.find(
    (item: { document_id: string }) => item.document_id === source.id,
  );
  expect(Buffer.from(original.content_base64, 'base64')).toEqual(pdf);
  const textBackup = await request.get(`/api/projects/${project.id}/export?include_pdf=false`, { headers });
  expect((await textBackup.json()).pdf_originals_included).toBe(false);
  await page.screenshot({
    path: 'artifacts/screenshots/multimodal-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
  await page.setViewportSize({ width: 390, height: 844 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.screenshot({
    path: 'artifacts/screenshots/multimodal-mobile.png',
    fullPage: true,
    animations: 'disabled',
  });
});
