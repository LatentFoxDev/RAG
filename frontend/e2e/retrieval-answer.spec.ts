import { test, expect, type Page } from '@playwright/test';

// Browser contract fixtures, not model-quality measurements. Backend snapshot ownership,
// freshness and idempotence are exercised separately by the API integration tests.
async function installFixture(page: Page, localAnswer = false) {
  const created = '2026-11-09T12:00:00Z';
  const project = {
    id: 'snapshot-ui-project',
    title: 'E2E 证据复用课题',
    question: '模型表现与证据位置有什么关系？',
    scope: '仅用于浏览器契约测试',
    archived: false,
    created_at: created,
    updated_at: created,
  };
  const quote = '本条内容是测试材料：相关信息位于开头时，模型表现较好。';
  const document = {
    id: 'snapshot-ui-document',
    project_id: project.id,
    title: 'E2E 证据论文',
    kind: 'text',
    content: `实验条件属于构造样例。\n${quote}\n不能外推为真实模型评测结果。`,
    url: '',
    authors: [],
    year: 2026,
    metadata: {},
    created_at: created,
  };
  const workspace = {
    project,
    documents: [document],
    claims: [],
    memories: [],
    reports: [],
    experiments: [],
    comparisons: [],
    messages: [],
  };
  const calls: { path: string; body: unknown }[] = [];
  let releaseAnswer: () => void = () => undefined;
  const answerReady = new Promise<void>((resolve) => (releaseAnswer = resolve));
  await page.route('**/api/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    if (request.method() === 'POST') calls.push({ path, body: request.postDataJSON() });
    if (path === '/api/settings')
      return route.fulfill({
        json: {
          model_configured: !localAnswer,
          answer_model_configured: true,
          local_answer_model_name: localAnswer ? 'qwen3.5-local-fixture' : '',
          model_name: localAnswer ? '' : 'browser-fixture',
          model_base_url: 'https://example.invalid/v1',
          search_provider: 'fixture',
          search_configured: true,
          ranker_loaded: false,
          api_token_required: false,
          capabilities: { semantic_search: true },
        },
      });
    if (path === '/api/projects') return route.fulfill({ json: [project] });
    if (path === `/api/projects/${project.id}/workspace`) return route.fulfill({ json: workspace });
    if (path === `/api/projects/${project.id}/retrieve/unified`)
      return route.fulfill({
        json: {
          snapshot_id: 'snapshot-ui-only-001',
          results: [
            {
              id: 'chunk:snapshot-ui-chunk',
              kind: 'chunk',
              chunk_id: 'snapshot-ui-chunk',
              document_id: document.id,
              title: document.title,
              locator: '段落 2',
              chunk_locator: '段落 2',
              text: quote,
              quote,
              score: 0.03,
              ranks: { text: 1 },
            },
          ],
          trace: { warnings: [], text_semantic_configured: true, visual_used: false, image_used: false },
        },
      });
    if (path === `/api/projects/${project.id}/answer-from-retrieval`) {
      await answerReady;
      return route.fulfill({
        json: {
          snapshot_id: 'snapshot-ui-only-001',
          answer: '在这条测试材料中，相关信息位于开头时表现较好。 [T1]',
          citations: [
            {
              source_id: 'T1',
              document_id: document.id,
              chunk_id: 'snapshot-ui-chunk',
              quote,
              locator: '段落 2',
            },
          ],
          visual_references: [],
          verification: { status: 'supported', reason: '仅验证浏览器呈现，不代表模型判断。' },
          answer_trace: { source_count: 1, image_count: 0, retrieval_reused: true },
          used_sources: [
            {
              source_id: 'T1',
              kind: 'chunk',
              document_id: document.id,
              chunk_id: 'snapshot-ui-chunk',
              title: document.title,
              locator: '段落 2',
              text: quote,
            },
          ],
        },
      });
    }
    return route.fulfill({ status: 404, json: { detail: `Unexpected fixture route: ${path}` } });
  });
  return { calls, project, quote, releaseAnswer };
}

test('local answer is available with the main model unconfigured', async ({ page }) => {
  const fixture = await installFixture(page, true);
  await page.goto('/');
  await expect(page.getByText('循证问答使用已配置的本地模型。')).toHaveCount(0);
  await page.getByLabel('检索问题', { exact: true }).fill('证据位于开头时表现如何？');
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  const generate = page.getByRole('button', { name: '根据这些结果回答', exact: true });
  await expect(generate).toHaveCount(0);
  fixture.releaseAnswer();
  await expect(page.getByText('在这条测试材料中，相关信息位于开头时表现较好。')).toBeVisible();
  expect(fixture.calls.map((call) => call.path.split('/').at(-1))).toEqual([
    'unified',
    'answer-from-retrieval',
  ]);
});

test('mocked snapshot contract: one retrieval, reused answer, original citation and invalidation', async ({
  page,
}) => {
  const fixture = await installFixture(page);
  await page.goto('/');
  const primary = page.getByRole('navigation', { name: '主要功能', exact: true });
  await expect(primary.getByRole('button')).toHaveText(['检索问答', '资料库']);
  await expect(page.getByRole('button', { name: '调研任务', exact: true })).not.toBeVisible();
  const question = '这篇论文中，相关信息位于开头时表现如何？';
  await page.getByLabel('检索问题', { exact: true }).fill(question);
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  await expect(page.getByText('检索结果 · 1 条')).toBeVisible();
  await expect(page.getByRole('button', { name: '查看文字原文', exact: true })).not.toBeVisible();
  const generate = page.getByRole('button', { name: '根据这些结果回答', exact: true });
  await expect(generate).toHaveCount(0);
  try {
    await expect(page.getByLabel('检索问题', { exact: true })).toBeDisabled();
    await expect.poll(() => fixture.calls.length).toBe(2);
    expect(fixture.calls).toEqual([
      {
        path: `/api/projects/${fixture.project.id}/retrieve/unified`,
        body: { query: question, limit: 8 },
      },
      {
        path: `/api/projects/${fixture.project.id}/answer-from-retrieval`,
        body: { snapshot_id: 'snapshot-ui-only-001' },
      },
    ]);
  } finally {
    fixture.releaseAnswer();
  }
  const answer = page.getByRole('region', { name: '本次回答', exact: true });
  await expect(answer).toContainText('在这条测试材料中，相关信息位于开头时表现较好。');
  await page.getByText(/^查看 1 条证据/).click();
  await expect(page.getByRole('article').getByText(fixture.quote)).toBeVisible();
  await expect(page.getByRole('article').getByText('已提供给模型')).toBeVisible();
  await expect(page.getByRole('article').getByText('已引用')).toBeVisible();
  await answer.getByRole('button', { name: '核对引用 T1' }).click();
  await expect(page.locator('dialog mark')).toHaveText(fixture.quote);
  await page.getByRole('button', { name: '关闭弹窗' }).click();
  expect(fixture.calls.filter((call) => call.path.endsWith('/retrieve/unified'))).toHaveLength(1);
  expect(fixture.calls.some((call) => call.path.endsWith('/chat'))).toBe(false);
  await page.getByLabel('检索问题', { exact: true }).fill('改问另一个研究问题');
  await expect(answer).toHaveCount(0);
  await expect(generate).toHaveCount(0);
  expect(fixture.calls).toHaveLength(2);
});

test('mocked navigation contract: the sidebar exposes the RAG workflow', async ({ page }) => {
  await installFixture(page);
  await page.goto('/');
  const sidebar = page.getByRole('complementary', { name: '工作台导航' });
  for (const label of ['高级工具', '课题概览', '论文对比', '证据审阅', '研究记忆', '研究报告', '实验记录']) {
    await expect(sidebar.getByText(label, { exact: true })).toHaveCount(0);
  }
  await expect(sidebar.getByRole('button', { name: '设置与备份' })).toBeVisible();
  await page
    .getByRole('navigation', { name: '主要功能', exact: true })
    .getByRole('button', {
      name: '检索问答',
      exact: true,
    })
    .click();
  await expect(page.getByLabel('检索问题', { exact: true })).toBeVisible();
});

test('mocked stale snapshot: keep the question, discard stale evidence and require explicit re-retrieval', async ({
  page,
}) => {
  const fixture = await installFixture(page);
  let attempts = 0;
  await page.route('**/answer-from-retrieval', async (route) => {
    attempts += 1;
    expect(route.request().postDataJSON()).toEqual({ snapshot_id: 'snapshot-ui-only-001' });
    await route.fulfill({ status: 409, json: { detail: '资料已变更，请重新检索后回答。' } });
  });
  await page.goto('/');
  await page.getByLabel('检索问题', { exact: true }).fill('请核对证据位置');
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  await expect(
    page.getByRole('alert').filter({ hasText: '资料已变更，请重新检索后回答。' }).first(),
  ).toBeVisible();
  await expect(page.getByLabel('检索问题', { exact: true })).toHaveValue('请核对证据位置');
  await expect(page.getByRole('region', { name: '本次回答', exact: true })).toHaveCount(0);
  await expect(page.getByRole('button', { name: '根据这些结果回答', exact: true })).toHaveCount(0);
  expect(attempts).toBe(1);
  expect(fixture.calls.filter((call) => call.path.endsWith('/retrieve/unified'))).toHaveLength(1);
});

test('mocked mobile workflow keeps the answer readable and evidence one disclosure away', async ({
  page,
}) => {
  await page.setViewportSize({ width: 390, height: 844 });
  const fixture = await installFixture(page);
  await page.goto('/');
  const question = page.getByLabel('检索问题', { exact: true });
  await expect(question).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.getByRole('button', { name: '打开导航', exact: true }).click();
  const navigation = page.getByRole('navigation', { name: '主要功能', exact: true });
  await expect(navigation.getByRole('button')).toHaveText(['检索问答', '资料库']);
  await navigation.getByRole('button', { name: '检索问答', exact: true }).click();
  await expect(page.getByRole('button', { name: '打开导航', exact: true })).toHaveAttribute(
    'aria-expanded',
    'false',
  );
  await question.fill('这篇论文提供了什么证据？');
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  await expect(page.getByText('检索结果 · 1 条')).toBeVisible();
  const fullEvidence = page.getByRole('button', { name: '查看文字原文', exact: true });
  await expect(fullEvidence).not.toBeVisible();
  const disclosure = page.locator('summary').filter({ hasText: /^查看 1 条证据/ });
  await disclosure.click();
  await expect(fullEvidence).toBeVisible();
  await fullEvidence.click();
  await expect(page.locator('dialog mark')).toHaveText(fixture.quote);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.getByRole('button', { name: '关闭弹窗', exact: true }).click();
  await disclosure.click();
  fixture.releaseAnswer();
  const answer = page.getByRole('region', { name: '本次回答', exact: true });
  await expect(answer).toContainText('在这条测试材料中，相关信息位于开头时表现较好。');
  await answer.getByRole('button', { name: '核对引用 T1' }).click();
  await expect(page.locator('dialog mark')).toHaveText(fixture.quote);
  await page.getByRole('button', { name: '关闭弹窗', exact: true }).click();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  expect(fixture.calls.filter((call) => call.path.endsWith('/retrieve/unified'))).toHaveLength(1);
  expect(fixture.calls.filter((call) => call.path.endsWith('/answer-from-retrieval'))).toHaveLength(1);
  await page.screenshot({ path: 'artifacts/screenshots/qa-redesign-mobile.png', fullPage: true });
});

test('mocked keyboard workflow sends with Enter but preserves newlines and IME confirmation', async ({
  page,
}) => {
  const fixture = await installFixture(page);
  await page.goto('/');
  const question = page.getByLabel('检索问题', { exact: true });
  await question.fill('第一行');
  await question.press('Shift+Enter');
  await expect(question).toHaveValue('第一行\n');
  expect(fixture.calls).toHaveLength(0);
  await question.fill('中文输入法确认词语');
  await question.dispatchEvent('compositionstart', { data: '证据' });
  await question.dispatchEvent('keydown', {
    key: 'Enter',
    code: 'Enter',
    keyCode: 229,
    isComposing: true,
    bubbles: true,
  });
  await question.dispatchEvent('compositionend', { data: '证据' });
  expect(fixture.calls).toHaveLength(0);
  await expect(question).toHaveValue('中文输入法确认词语');
  await question.press('Enter');
  await expect(page.getByText('检索结果 · 1 条')).toBeVisible();
  await expect.poll(() => fixture.calls.length).toBe(2);
  fixture.releaseAnswer();
  expect(fixture.calls).toEqual([
    {
      path: `/api/projects/${fixture.project.id}/retrieve/unified`,
      body: { query: '中文输入法确认词语', limit: 8 },
    },
    {
      path: `/api/projects/${fixture.project.id}/answer-from-retrieval`,
      body: { snapshot_id: 'snapshot-ui-only-001' },
    },
  ]);
  await expect(page.getByRole('region', { name: '本次回答' })).toBeVisible();
});
