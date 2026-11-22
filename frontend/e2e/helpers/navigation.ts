import { expect, type Page } from '@playwright/test';

/** Navigate through the visible advanced-tools disclosure, including on mobile. */
export async function openAdvancedTool(page: Page, name: string) {
  const target = page.getByRole('navigation', { name: '高级工具', exact: true }).getByRole('button', {
    name,
    exact: true,
  });
  if (!(await target.isVisible())) await page.getByText('高级工具', { exact: true }).click();
  await expect(target).toBeVisible();
  await target.click();
}
