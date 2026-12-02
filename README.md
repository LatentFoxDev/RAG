# RAG

RAG 是面向科研论文的检索增强问答工作台。导入 PDF 后，可以检索证据、基于本次检索结果生成回答，并从引用回到论文原页。

## 启动

在 Windows 的仓库根目录运行以下命令。首次安装需要 Python 3.11 和 Node.js 20.19+ 或 22.12+。

```powershell
.\setup.ps1
```

按下文在 `.env` 配置模型，或先使用基础检索。然后启动工作台。

```powershell
.\start.ps1
```

打开 **http://127.0.0.1:8765**。也可以双击 `启动科研工作台.cmd`。按 Ctrl+C 停止服务。

安装后可运行 `.\.venv\Scripts\rag.exe --help` 查看命令行选项。源码入口为 `python -m research_agent.cli`，在线 API 文档位于服务的 `/docs`。

## 模型怎么接

在仓库根目录的 `.env` 配置支持 `chat/completions` 的模型接口。只做资料管理和基础检索时，可以先留空模型配置。

```dotenv
RESEARCH_MODEL_BASE_URL=https://api.deepseek.com/v1
RESEARCH_MODEL_NAME=填写服务商提供的模型名
RESEARCH_MODEL_API_KEY=填写自己的密钥
RESEARCH_MODEL_JSON_MODE=true
```

配置独立的 Embedding 服务可启用文本语义检索。工作台也支持本地兼容推理服务、本地向量和 PDF 页面视觉检索，配置见[使用指南](docs/USER_GUIDE.md)。已有模型权重可按[恢复说明](MODEL_WEIGHTS.md)从 Release 下载。

## 使用流程

1. 在“资料库”导入 PDF、Word、Markdown 或 TXT。新导入的 PDF 按页保留章节路径，在同页同节内按自然段组织原文。标题可随章节跨页延续。
2. 在“检索问答”输入问题。BM25 和已启用的语义检索都给完整的 Chunk 打分。两路按 Chunk ID 融合排名，主文字混合检索再用 BGE 重排，随后按 Chunk ID 取回原文及定位。启用多模态后，PDF 页面也可以通过独立的视觉检索参与候选融合。
3. 点击“根据这些结果回答”。生成复用本批候选，选中引用后可展开原页。配置视觉回答模型时，命中的论文页也可作为生成输入。

[使用指南](docs/USER_GUIDE.md)介绍多模态启动、问答与高级工具。[文档目录](docs/README.md)收录 API、训练方法、评测和历史实验。

## 结构

| 路径 | 职责 |
| --- | --- |
| `frontend/` | React + TypeScript 工作台与浏览器测试 |
| `research_agent/api.py` | FastAPI 接口、访问控制与请求处理 |
| `research_agent/documents.py`、`structured_chunks.py` | 文档解析、章节与段落切分、来源定位 |
| `research_agent/retrieval.py`、`lexical_index.py`、`text_vectors.py` | SQLite 倒排索引、Chunk 向量与混合排序 |
| `research_agent/unified_retrieval.py` | 文字与页面视觉候选融合 |
| `research_agent/workflow.py`、`db.py` | LangGraph 调研流程、SQLite 存储与审计 |
| `research_agent/learning/`、`scripts/` | 训练、评估与运维命令 |
| `tests/` | 后端、接口与算法测试 |

## 测试与质量

在仓库根目录运行后端检查，再进入 `frontend` 运行前端检查。

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=research_agent --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check research_agent tests scripts
cd frontend
npm run typecheck
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

浏览器测试默认使用独立测试数据目录。测试方式与覆盖范围见[验证报告](docs/VALIDATION.md)。

## 数据与边界

默认仅监听本机，数据保存在仓库根目录的 `data/`，模型配置保存在服务端 `.env`。新导入的 PDF 需要有可提取的文字层，纯扫描 PDF 可以先做 OCR。更多信息见[备份与使用边界](docs/USER_GUIDE.md#数据与边界)和 [API 契约](API_CONTRACT.md)。
