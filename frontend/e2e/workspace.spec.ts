import { test, expect } from '@playwright/test';
import { readFile } from 'node:fs/promises';

test.beforeEach(async ({ page }) => {
  if (process.env.E2E_API_TOKEN)
    await page.addInitScript(
      (token) => sessionStorage.setItem('research-agent-access-token', token),
      process.env.E2E_API_TOKEN,
    );
});

test('real teaching sample: mobile RAG navigation and backup retain stored records', async ({
  page,
  request,
}) => {
  const headers = process.env.E2E_API_TOKEN ? { Authorization: `Bearer ${process.env.E2E_API_TOKEN}` } : {};
  const created = await request.post('/api/demo', { headers });
  expect(created.ok()).toBeTruthy();
  const { project_id: projectId } = await created.json();
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), projectId);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto('/');
  await expect(page.getByText('教学示例工作区', { exact: false })).toBeVisible();
  await page.getByRole('button', { name: '为什么按查询分组？' }).click();
  await expect(page.getByLabel('检索问题')).toHaveValue('根据示例资料 B，按查询分组是为了防止什么情况？');
  await page.getByRole('button', { name: '测试集能否用于调参？' }).click();
  await expect(page.getByLabel('检索问题')).toHaveValue('根据示例资料 B，最终测试集不参与什么？');
  const menu = page.getByRole('button', { name: '打开导航' });
  await menu.click();
  await page.getByRole('button', { name: '资料库', exact: true }).click();
  await expect(page.getByRole('heading', { name: '资料库', exact: true })).toBeVisible();
  await expect(page.locator('.topbar')).not.toContainText('资料库');
  await expect(page.locator('.topbar')).toHaveCSS('border-bottom-width', '0px');
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await menu.click();
  await expect(menu).toHaveAttribute('aria-expanded', 'true');
  await page.getByRole('button', { name: '设置与备份', exact: true }).click();
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: '下载课题备份' }).click();
  const backup = JSON.parse(await readFile(await (await downloading).path(), 'utf8'));
  expect(backup.project.id).toBe(projectId);
  expect(backup.documents.length).toBeGreaterThan(0);
  expect(backup.claims.length).toBeGreaterThan(0);
  expect(backup.reports.length).toBeGreaterThan(0);
});

test('real API: project, document, evidence retrieval and backup', async ({ page }) => {
  const title = `E2E 工具调用研究 ${Date.now()}`;
  await page.goto('/');
  await page.getByRole('button', { name: '新建课题', exact: true }).click();
  const projectDialog = page.getByRole('dialog', { name: '创建研究课题' });
  await projectDialog.getByLabel('课题名称', { exact: true }).fill(title);
  await projectDialog.getByLabel('核心研究问题').fill('工具描述是否影响小模型选择工具的准确率？');
  await projectDialog.getByLabel('研究范围（可选）').fill('固定数据集与随机种子，比较描述方式。');
  await projectDialog.getByRole('button', { name: '创建课题', exact: true }).click();
  await expect(page.getByLabel('选择课题').locator('option:checked')).toHaveText(title);

  await page.getByRole('button', { name: '资料库', exact: true }).click();
  await expect(page.getByRole('heading', { name: '资料库', exact: true })).toBeVisible();
  await expect(page.locator('.topbar')).toBeHidden();
  await page.getByRole('button', { name: '粘贴一段文本' }).click();
  const dialog = page.getByRole('dialog');
  await dialog.getByLabel('资料标题').fill('受控实验原始记录');
  await dialog
    .getByLabel('原始文本')
    .fill(
      '工具描述实验使用固定数据集。精简描述组选择准确率为 0.72，完整描述组准确率为 0.81。该结果来自一次测量，尚不能认定统计显著性。',
    );
  await dialog.getByRole('button', { name: '保存到资料库' }).click();
  await expect(page.getByRole('button', { name: /受控实验原始记录/ })).toBeVisible();
  await page.getByRole('button', { name: /受控实验原始记录/ }).click();
  await expect(page.getByRole('article')).toContainText('尚不能认定统计显著性');
  await page.getByRole('button', { name: '关闭弹窗' }).click();

  await page.getByRole('button', { name: '导入资料', exact: true }).click();
  await page.getByLabel('上传研究资料').setInputFiles({
    name: '评测补充笔记.md',
    mimeType: 'text/markdown',
    buffer: Buffer.from('# 评测约束\n所有实验使用相同的数据划分与固定种子。', 'utf-8'),
  });
  await page.getByRole('button', { name: '保存到资料库' }).click();
  await expect(page.getByRole('button', { name: /评测补充笔记/ })).toBeVisible();
  await page.getByRole('button', { name: '导入资料', exact: true }).click();
  await page.getByRole('tab', { name: '网页链接' }).click();
  await page.getByLabel('网页地址').fill('http://127.0.0.1/private');
  await page.getByRole('button', { name: '保存到资料库' }).click();
  await expect(page.getByRole('dialog').getByRole('alert')).toBeVisible();
  await page.getByRole('button', { name: '关闭弹窗' }).click();

  await page.getByRole('button', { name: '检索问答', exact: true }).click();
  await page.getByLabel('检索问题').fill('工具描述准确率');
  await page.getByRole('button', { name: '检索资料', exact: true }).click();
  await page
    .locator('summary')
    .filter({ hasText: /^查看 \d+ 条证据/ })
    .click();
  await expect(page.getByRole('button', { name: '查看文字原文' }).first()).toBeVisible();

  await page.getByRole('button', { name: '设置与备份', exact: true }).click();
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: '下载课题备份' }).click();
  const downloaded = await downloading;
  expect(downloaded.suggestedFilename()).toContain('备份.json');
  await page.reload();
  await expect(page.getByLabel('选择课题').locator('option:checked')).toHaveText(title);
  await expect(page.getByRole('heading', { name: title, exact: true })).toBeVisible();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/workspace-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
});

test('deletion confirms the target and restores the next conversation and project', async ({
  page,
  request,
}, info) => {
  const headers = process.env.E2E_API_TOKEN ? { Authorization: 'Bearer ' + process.env.E2E_API_TOKEN } : {};
  const project = async (title: string) => {
    const response = await request.post('/api/projects', { headers, data: { title, question: '论文评测' } });
    expect(response.ok()).toBeTruthy();
    return (await response.json()).id as string;
  };
  const keep = await project('跨页证据分析');
  const pid = await project('大模型数学推理能力评测');
  const base = '/api/projects/' + pid;
  const create = async (query: string) => {
    const { id } = await (await request.post(base + '/conversations', { headers })).json();
    const search = await request.post(base + '/retrieve/unified', {
      headers,
      data: { conversation_id: id, query },
    });
    expect(search.ok()).toBeTruthy();
    return id;
  };
  await request.post(base + '/documents', {
    headers,
    data: { title: '评测集', content: '推理模型的数学评测结果和基线模型对比。' },
  });
  const earlier = await create('基线模型对比');
  const current = await create('推理模型的数学评测结果');
  await page.goto('/?project=' + pid);
  const input = page.getByLabel('检索问题', { exact: true });
  await expect(input).toHaveValue('推理模型的数学评测结果');
  await page.locator('#workspace-navigation').screenshot({ path: info.outputPath('sidebar.png') });
  const remove = page.getByRole('button', { name: '删除对话「推理模型的数学评测结果」' });
  await remove.click();
  const dialog = page.getByRole('dialog');
  await expect(dialog).toContainText('推理模型的数学评测结果');
  await page.screenshot({ path: info.outputPath('conversation.png') });
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  await expect(input).toHaveValue('推理模型的数学评测结果');
  await remove.click();
  await dialog.getByRole('button', { name: '确认删除对话' }).click();
  await expect(input).toHaveValue('基线模型对比');
  await expect(remove).toHaveCount(0);
  expect(await page.evaluate((key) => localStorage.getItem(key), 'conversation:' + pid)).toBe(earlier);
  expect((await request.get(base + '/conversations/' + current + '/retrieval', { headers })).status()).toBe(
    404,
  );
  await page.reload();
  await expect(input).toHaveValue('基线模型对比');
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: '打开导航' }).click();
  await page.getByRole('button', { name: '删除对话「基线模型对比」' }).click();
  await dialog.getByRole('button', { name: '确认删除对话' }).click();
  await expect(input).toHaveValue('');
  const removeProject = page.getByRole('button', { name: '删除课题', exact: true });
  await removeProject.click();
  await expect(dialog).toContainText('大模型数学推理能力评测');
  await page.screenshot({ path: info.outputPath('project.png') });
  await dialog.getByRole('button', { name: '取消' }).click();
  await expect(page.getByLabel('选择课题')).toHaveValue(pid);
  await removeProject.click();
  await dialog.getByRole('button', { name: '确认删除课题' }).click();
  await expect(page.getByLabel('选择课题')).toHaveValue(keep);
  await expect(page).toHaveURL(new RegExp('project=' + keep));
  await page.reload();
  await expect(page.getByLabel('选择课题')).toHaveValue(keep);
  expect((await request.get(base + '/workspace', { headers })).status()).toBe(404);
});

test('conversations restore pending searches and stay inside the selected project', async ({
  page,
  request,
}) => {
  const headers = process.env.E2E_API_TOKEN ? { Authorization: 'Bearer ' + process.env.E2E_API_TOKEN } : {};
  const ids: string[] = [];
  for (const title of ['对话甲', '对话乙']) {
    const project = await request.post('/api/projects', { headers, data: { title, question: '检索方法' } });
    const { id } = await project.json();
    ids.push(id);
    const doc = await request.post('/api/projects/' + id + '/documents', {
      headers,
      data: { title: title + '原文', content: '关键词检索和向量检索使用同一评测集。' },
    });
    expect(doc.ok()).toBeTruthy();
  }
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), ids[0]);
  await page.goto('/');
  const question = page.getByLabel('检索问题', { exact: true });
  const sidebar = page.getByRole('region', { name: '课题对话' });
  const create = sidebar.getByRole('button', { name: '新建对话' });
  const query = async (text: string) => {
    await question.fill(text);
    await question.press('Enter');
    await expect(sidebar.getByRole('button', { name: text, exact: true })).toHaveAttribute(
      'aria-current',
      'page',
    );
    await expect(page.getByText('检索结果 · 1 条')).toBeVisible();
  };
  await query('关键词检索');
  await create.click();
  await expect(question).toHaveValue('');
  await expect(page.getByText('检索结果 · 1 条')).toHaveCount(0);
  await query('向量检索');
  await sidebar.getByRole('button', { name: '关键词检索', exact: true }).click();
  await expect(question).toHaveValue('关键词检索');
  await page.reload();
  await expect(question).toHaveValue('关键词检索');
  await expect(page.getByText('检索结果 · 1 条')).toBeVisible();
  await page.getByLabel('选择课题').selectOption(ids[1]);
  await expect(question).toHaveValue('');
  await expect(sidebar.getByText('关键词检索')).toHaveCount(0);
  await create.click();
  await expect(sidebar.getByRole('button', { name: '新对话', exact: true })).toHaveAttribute(
    'aria-current',
    'page',
  );
  await query('评测集');
  await page.getByLabel('选择课题').selectOption(ids[0]);
  await expect(question).toHaveValue('关键词检索');
  await expect(sidebar.getByText('评测集')).toHaveCount(0);
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: '打开导航' }).click();
  await sidebar.getByRole('button', { name: '向量检索', exact: true }).click();
  await expect(question).toHaveValue('向量检索');
  await expect(page.getByRole('button', { name: '打开导航' })).toHaveAttribute('aria-expanded', 'false');
});
