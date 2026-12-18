# 知序前端

React、TypeScript、Vite。所有业务数据通过 `/api` 读写，没有离线假回复。教学示例只有明确点击载入时才创建。以下命令从 `frontend/` 目录执行。

```powershell
npm ci
npm run dev
```

开发服务默认将 `/api` 转发到 `http://127.0.0.1:8765`。可通过 `RESEARCH_API_URL` 调整开发代理；生产构建由后端直接提供 `dist/`。

```powershell
npm run typecheck
npm test
npm run build
```

浏览器端到端测试使用真实 API，会创建带 E2E 标记的课题、教学示例和资料。默认由 Playwright 在端口 8876 启动隔离后端，数据写入系统临时目录，明确禁用模型凭据。请先安装后端依赖并构建最新的 `dist/`。

```powershell
npx playwright install chromium
npm run test:e2e
```

默认优先使用项目 `.venv` 的 Python，CI 可使用 `RESEARCH_E2E_PYTHON` 指定解释器。设置 `E2E_BASE_URL` 会跳过自动启动后端，请只指向独立测试数据服务。启用访问保护时，设置 `E2E_API_TOKEN`。测试报告保存在 `playwright-report/`、`test-results/`，交付截图保存在 `artifacts/screenshots/`。测试不会清理或覆盖已有课题。

浏览器仅在 `sessionStorage` 保存本地访问令牌。问答的 Markdown 禁用原始 HTML 和远程图片自动加载，引用链接只允许 HTTP(S)。

“检索问答”融合文字检索和已启用的 PDF 页面视觉检索，直接使用提交的问题或图片。配置视觉回答模型后，“根据这些结果回答”会将命中的论文页和文字证据提供给模型。回答中的引用可打开原文核对。
