# 知序

知序是面向科研论文的检索增强问答工作台。导入 PDF 后，可以检索证据、基于本次检索结果生成回答，并从引用回到论文原页。

## 启动

在 Windows 的仓库根目录运行以下命令。首次安装需要 Python 3.11 和 Node.js 20.19+ 或 22.12+。

```powershell
.\setup.ps1
```

安装本地 Qwen3.5-2B 后，普通启动默认用它回答。未使用 `.env` 或外部服务配置，且项目内已备齐多模态环境、MiniLM、ColSmol、SigLIP2 和 Qwen3-VL-Reranker-2B NF4 权重时，会自动启用完整检索和重排。视觉模型按需加载。只有文字向量环境时，可用 MiniLM 做语义检索。运行 `.\start.ps1 -SkipLocalLaunch` 可跳过本地服务自动启动。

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


### 本地循证问答

Windows 下双击「启动科研工作台」或运行 `.\start.ps1`，默认读取 `models/qwen35-2b-eval` 中的 `Qwen3.5-2B-Q4_K_M.gguf` 和 `mmproj-BF16.gguf`，使用 `models/local-vlm-generator/runtime` 中的 llama.cpp。推理服务仅监听 `127.0.0.1:8894`。在“设置与备份”中点击“测试本地模型连接”可验证服务。生成和逐项复核均在本机完成。

未安装 2B 目录时，普通启动沿用已有配置。已指定本地回答服务地址时优先使用该服务。直接运行 `.\start_local_answer.ps1` 可明确启动 2B，使用 `-Cpu` 切换到 CPU，使用 `-Checkpoint base` 切换回原来的 0.8B。

已安装 V8 实验包时，可从项目目录运行 `./start_local_answer.ps1 -Checkpoint v8 -Multimodal` 复查模型。质量对照及联调记录见 [本地循证生成实验台账](docs/LOCAL_VLM_EXPERIMENTS.md)。

已准备多模态检索权重时，运行以下命令使用现有文字向量、页面检索和重排配置。没有可用的 CUDA 设备时，可加上 `-Cpu`。

```powershell
.\start_local_answer.ps1 -Multimodal
```

单独运行推理服务时，可在环境中设置 `RESEARCH_LOCAL_ANSWER_BASE_URL` 与 `RESEARCH_LOCAL_ANSWER_MODEL_NAME`。

## 使用流程

每个课题都有自己的对话列表。点击侧栏的“新建对话”，或在空白课题中直接提问。对话以首个问题命名，同一课题的对话共享资料库，各自保留问答和引用。切回课题时会打开上次选中的对话，并恢复最近一次尚未回答的检索。升级前的问答可在“原有对话”中查看。

1. 在“资料库”导入 PDF、Word、Markdown 或 TXT。新导入的 PDF 按页保留章节路径，在同页同节内按自然段组织原文。标题可随章节跨页延续。
2. 在“检索问答”输入问题。系统会用文字问题检索资料和 PDF 图表。BM25 和已启用的语义检索都给完整的 Chunk 打分，两路按 Chunk ID 融合排名并取回原文及定位。启用多模态后，文字候选和视觉检索得到的 PDF 页共同参加融合。配置图文重排模型后，再对融合候选统一重排。
3. 按回车或点击“提问”。有回答模型和可用证据时，系统自动使用本批候选生成回答并核查引用。点击引用可核对原页。前端默认隐藏以图搜图入口。如需恢复，在启动前端开发服务或构建前设置 `VITE_IMAGE_QUERY=1`。

[使用指南](docs/USER_GUIDE.md)介绍资料导入、多模态检索、问答和引用。[文档目录](docs/README.md)收录 API、训练方法、评测和历史实验。

## 结构

| 路径 | 职责 |
| --- | --- |
| `frontend/` | React + TypeScript 工作台与浏览器测试 |
| `research_agent/api.py` | FastAPI 接口、访问控制与请求处理 |
| `research_agent/documents.py`、`structured_chunks.py` | 文档解析、章节与段落切分、来源定位 |
| `research_agent/retrieval.py`、`lexical_index.py`、`text_vectors.py` | SQLite 倒排索引、Chunk 向量与混合排序 |
| `research_agent/unified_retrieval.py` | 文字与页面视觉候选融合 |
| `research_agent/text_retrieval.py`、`db.py` | 文字索引与检索、SQLite 存储与审计 |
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
