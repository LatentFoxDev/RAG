import { test, expect } from '@playwright/test';
import { openAdvancedTool } from './helpers/navigation';

test.beforeEach(async ({ page }) => {
  if (process.env.E2E_API_TOKEN)
    await page.addInitScript(
      (token) => sessionStorage.setItem('research-agent-access-token', token),
      process.env.E2E_API_TOKEN,
    );
});

test('real API: project, document, evidence retrieval, memory version, experiment and backup', async ({
  page,
}) => {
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
  await page.getByRole('button', { name: '粘贴一段文本' }).click();
  let dialog = page.getByRole('dialog');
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

  await openAdvancedTool(page, '研究记忆');
  await page.getByRole('button', { name: '新增记忆' }).click();
  dialog = page.getByRole('dialog');
  await dialog.getByLabel('记忆类型').selectOption('decision');
  await dialog.getByLabel('记忆内容').fill('所有对照实验固定同一份评测数据。');
  await dialog.getByRole('button', { name: '保存记忆' }).click();
  await expect(page.getByText('所有对照实验固定同一份评测数据。', { exact: true })).toBeVisible();
  await page.getByRole('button', { name: '编辑记忆' }).click();
  await page.getByLabel('记忆内容').fill('所有对照实验固定同一份评测数据，并重复三个随机种子。');
  await page.getByRole('button', { name: '保存记忆' }).click();
  await page.getByRole('button', { name: '查看记忆历史' }).click();
  await expect(page.getByRole('dialog', { name: '记忆版本与变更' })).toContainText('重复三个随机种子');
  await expect(page.getByText('查看修改前后').first()).toBeVisible();
  await page.getByRole('button', { name: '关闭弹窗' }).click();

  await openAdvancedTool(page, '实验记录');
  await page.getByRole('button', { name: '记录实验', exact: true }).click();
  dialog = page.getByRole('dialog');
  await dialog.getByLabel('实验名称').fill('工具描述长度对照');
  await dialog.getByLabel('待验证的假设').fill('较完整的描述可能提升工具选择准确率。');
  await dialog.getByLabel('实验配置（JSON）').fill('{"seed":42,"dataset":"controlled-v1"}');
  await dialog.getByLabel('结果指标（JSON）').fill('{"accuracy":0.81}');
  await dialog.getByRole('button', { name: '保存实验' }).click();
  await expect(page.getByRole('heading', { name: '工具描述长度对照' })).toBeVisible();
  await expect(page.getByText('0.81', { exact: true })).toBeVisible();

  await page.getByRole('button', { name: '设置与备份', exact: true }).click();
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: '下载课题备份' }).click();
  const downloaded = await downloading;
  expect(downloaded.suggestedFilename()).toContain('备份.json');
  await page.reload();
  await expect(page.getByLabel('选择课题').locator('option:checked')).toHaveText(title);
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/workspace-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
});

test('real teaching sample: evidence review, report version, export and responsive navigation', async ({
  page,
  request,
}) => {
  const headers = process.env.E2E_API_TOKEN ? { Authorization: `Bearer ${process.env.E2E_API_TOKEN}` } : {};
  const sample = await request.post('/api/demo', { headers });
  expect(sample.ok()).toBeTruthy();
  const { project_id } = await sample.json();
  await page.addInitScript((id) => localStorage.setItem('research-agent-project', id), project_id);
  await page.goto('/');
  await expect(page.getByText('教学示例工作区 · 演示材料不代表真实研究结论')).toBeVisible();
  await openAdvancedTool(page, '证据审阅');
  await page.getByRole('button', { name: '人工审阅', exact: true }).first().click();
  await expect(page.getByLabel('证据状态')).toHaveValue('');
  await expect(page.getByLabel('审阅理由')).toHaveValue('');
  await expect(page.getByRole('button', { name: '保存审阅' })).toBeDisabled();
  await page.getByText('查看引用所在完整片段').click();
  await expect(page.locator('.review-source-context')).toBeVisible();
  await page.getByLabel('证据状态').selectOption('partial');
  await page.getByLabel('审阅理由').fill('只支持此教学示例中的有限观察，不能推广。');
  await page.getByRole('button', { name: '保存审阅' }).click();
  await expect(page.getByText('只支持此教学示例中的有限观察，不能推广。')).toBeVisible();
  const auditPanel = page.locator('.evidence-audit-panel').first();
  await auditPanel.locator('summary').click();
  await expect(auditPanel.getByRole('button', { name: '发起模型复核' })).toBeDisabled();
  await auditPanel.getByRole('button', { name: '查看已保存复核' }).click();
  await expect(auditPanel.getByText('暂无已保存的逐条复核记录。')).toBeVisible();
  await auditPanel.locator('summary').click();
  await page.getByRole('button', { name: '关闭通知', exact: true }).click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/evidence-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
  await page.locator('.evidence-quote').first().click();
  await expect(page.locator('dialog mark')).toBeVisible();
  await page.screenshot({
    path: 'artifacts/screenshots/evidence-source-desktop.png',
    animations: 'disabled',
  });
  await page.getByRole('button', { name: '关闭弹窗' }).click();
  await openAdvancedTool(page, '研究报告');
  const evidenceIndex = page.getByRole('region', { name: '报告证据索引' });
  await expect(evidenceIndex.getByText('C1', { exact: true })).toBeVisible();
  await evidenceIndex
    .getByRole('button', { name: /查看原文/ })
    .first()
    .click();
  await expect(page.locator('dialog mark')).toBeVisible();
  await page.getByRole('button', { name: '关闭弹窗' }).click();
  await page.getByRole('button', { name: '编辑', exact: true }).click();
  const body = page.getByLabel('正文（Markdown）');
  await body.fill((await body.inputValue()) + '\n\n## 人工复核记录\n本报告仅用于教学示例。');
  await page.getByRole('button', { name: '资料库', exact: true }).click();
  const leaveDialog = page.getByRole('dialog', { name: '报告还有未保存修改' });
  await expect(leaveDialog).toBeVisible();
  await leaveDialog.getByRole('button', { name: '继续编辑' }).click();
  await expect(body).toHaveValue(/人工复核记录/);
  let releaseSave!: () => void;
  const pendingSave = new Promise<void>((resolve) => {
    releaseSave = resolve;
  });
  await page.route('**/api/projects/*/reports/*', async (route) => {
    if (route.request().method() === 'PATCH') await pendingSave;
    await route.continue();
  });
  await page.getByRole('button', { name: '保存新版本' }).click();
  try {
    await expect(body).toBeDisabled();
    await expect(page.getByRole('button', { name: '保存新版本' })).toBeDisabled();
    await expect(page.getByRole('button', { name: '导出已保存版本' })).toBeDisabled();
  } finally {
    releaseSave();
  }
  await expect(page.getByRole('status')).toContainText('报告新版本已保存');
  await page.unroute('**/api/projects/*/reports/*');
  const downloading = page.waitForEvent('download');
  await page.getByRole('button', { name: '导出已保存版本' }).click();
  expect((await downloading).suggestedFilename()).toMatch(/\.md$/);
  await page.getByRole('button', { name: '关闭通知', exact: true }).click();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/report-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
  await openAdvancedTool(page, '课题概览');
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/sample-desktop.png',
    fullPage: true,
    animations: 'disabled',
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.getByRole('button', { name: '打开导航' }).click();
  await openAdvancedTool(page, '课题概览');
  await expect(page.getByRole('heading', { name: '课题概览', exact: true })).toBeVisible();
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)).toBeTruthy();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({
    path: 'artifacts/screenshots/workspace-mobile.png',
    fullPage: true,
    animations: 'disabled',
  });
});
