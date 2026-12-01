# RAG 前端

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

浏览器仅在 `sessionStorage` 保存本地访问令牌，不接收模型 API 密钥。报告 Markdown 禁用原始 HTML 与远程图片自动加载，引用链接只允许 HTTP(S)。

论文对比页支持选择 2–5 篇当前课题资料，按研究问题、方法、数据集、实验设置、指标与局限进行比较。逐格显示引文、来源范围和适用条件，历史比较保存当时快照；“片段未找到”不等于全文没有。生成比较会调用后端配置的模型，未配置模型时可以浏览已有记录。

报告有未保存修改时，切换页面、课题或报告版本前会提示保留或丢弃；保存失败时保留输入。问答核查状态是模型辅助判断，仍需人工复核。设置页的“主模型已配置”仅表示配置存在，不是连接测试结果。

`e2e/comparison.spec.ts` 使用真实隔离后端保存资料，显式模拟比较接口响应来验证表格、原文定位与移动布局；它不衡量模型质量，也不验证比较结果持久化。真实比较服务契约与持久化由后端集成测试覆盖。

“检索问答”融合文字检索和已启用的 PDF 页面视觉检索。检索阶段可让主模型基于问题和候选原文判断是否补检，界面展示每轮查询、来源与停止原因。在“根据这些结果回答”阶段，配置了视觉回答模型时，命中的论文页可随文字证据一起输入模型。需要教学对照时，展开“教学与历史工具”，可查看 BM25、向量或 RRF 的排名。

`e2e/multiround.spec.ts` 使用隔离的模拟模型服务验证多轮流程；`e2e/multiround-gpu.spec.ts` 在此基础上验证真实 GPU 页面检索。
