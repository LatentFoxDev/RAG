# 知序 · ResearchAgent

面向科研资料的中文 RAG 工作台。主界面提供“检索问答”和“资料库”：先找到证据，再根据本批结果回答并核对引用。Agent 调研、论文对比、主张审阅、报告、记忆和实验记录保留在默认收起的“高级工具”中。

## 启动

本项目使用独立 `.venv` 和 `frontend/node_modules`，数据仅写入本项目 `data/`。不修改旁边的 MiniMind 或仿真项目。

首次安装（Python 3.11、Node.js 20.19+ 或 22.12+）：

```powershell
.\setup.ps1
```

填写项目根目录 `.env` 中的模型配置，然后运行：

```powershell
.\start.ps1
```

打开 **http://127.0.0.1:8765**。也可双击 `启动科研工作台.cmd`。停止服务用 Ctrl+C。

本机的论文图文检索可双击 `启动科研工作台（多模态）.cmd`，打开 **http://127.0.0.1:8766**。上传 PDF 后进入“检索问答”，系统自动整合已启用的文字和页面视觉检索，并可使用多模态重排。检索完成后点击“根据这些结果回答”，复用本批证据；通过 DeepSeek 官方接口配置主模型后，可将最多 4 张命中的论文原页和相关文字发给视觉回答模型，页面引用可以展开查看原页。模型可能读错图表，页面引用也不等于结论已证实。详见 [视觉证据问答与评估](docs/VISUAL_EVIDENCE_ANSWER_2026-11-04.md)、[多模态检索](docs/MULTIMODAL_RETRIEVAL.md)和[多模态重排](docs/MULTIMODAL_RERANKER.md)。

配置文字 CrossEncoder 后，可在文字候选上先运行 BGE 重排，再与页面检索融合并使用 Qwen 图文重排；支持经独立 SSH 隧道使用远程文字模型。Qwen 作为可选重排器；DeepSeek 是视觉回答模型。旧的[两级重排记录](docs/TEXT_BGE_QWEN_PIPELINE.md)保留当时的验证状态，问答接入后的新状态以[视觉证据问答](docs/VISUAL_EVIDENCE_ANSWER_2026-11-04.md)为准。

本机需要同时开启 CPU 语义向量服务时，可双击 `启动科研工作台（本地向量）.cmd`；这个快捷入口针对当前电脑已有的 `D:\conda\python.exe`。向量模型初次加载可能需要几十秒和约 1 GB 内存，关闭工作台时会停止由它启动的向量进程。其他机器可以显式指定安装了 `sentence-transformers` 和 PyTorch 的 Python：

```powershell
.\start_with_local_embedding.ps1 -EmbeddingPython C:\你的环境\python.exe
```

也可双击 `启动科研工作台（长文本向量）.cmd`，或在上述命令后加 `-LongText`：它将长片段按重叠 token 窗口分别编码后加权平均，避免只读取开头；单条文本最多 64 个窗口，超限会报错。该模式使用独立的模型 ID 与缓存，不能混用旧向量或旧排序器权重；当前仅完成结构与小样本运行验证，尚不能证明检索效果优于原模型。窗口向量平均也可能稀释片段局部信息。

该入口需要本地模型文件，运行时不会自动下载，也不会把论文发给向量模型服务之外的其他向量供应商；服务仅监听 `127.0.0.1`。本地模型为固定版本的 [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)（模型卡标为 Apache-2.0）。权重约 470 MB，未提交进代码仓库；向他人交付时仍需按模型和依赖许可保留相应声明。服务强制 CPU、校验权重哈希、不运行远程自定义代码。已有 `huggingface_hub` 的独立环境可以在项目根目录执行以下命令准备推理文件；把 Python 路径替换成自己的环境：

```powershell
D:\conda\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42', local_dir='models/multilingual-minilm-e8f8c211', allow_patterns=['model.safetensors','tokenizer.json','tokenizer_config.json','config.json','modules.json','sentence_bert_config.json','special_tokens_map.json','1_Pooling/config.json','config_sentence_transformers.json'])"
```

模型原始配置最多读取输入的前 **128 个 token（含特殊 token）**，使用原始模式时，超长片段后半部分不会进入语义向量；原文显示与引用仍指向完整保存片段。这个限制会影响召回，尤其是较长论文分块，应在实验中单独评估。普通 `启动科研工作台.cmd` 入口不启动本地向量服务；没有另配 Embedding 时只使用 BM25。

已经安装好的环境可以直接启动。默认仅监听本机。源码启动入口为 `python -m research_agent.cli`，API 文档在 `/docs`。

## 模型怎么接

主语言模型使用支持 `chat/completions` 的兼容 API，负责规划、阅读、核验判断和写作。无需在本机加载大型语言模型。配置示例：

```dotenv
RESEARCH_MODEL_BASE_URL=https://api.deepseek.com/v1
RESEARCH_MODEL_NAME=填写服务商提供的准确模型名
RESEARCH_MODEL_API_KEY=填写自己的密钥
RESEARCH_MODEL_JSON_MODE=true
```

模型必须可靠地输出结构化 JSON。若服务商不支持 `response_format`，可以设置 `RESEARCH_MODEL_JSON_MODE=false`；程序仍严格校验结果。模型输出被截断、引用不存在、接口出错都会明确报错或降级为证据不足，不用虚构结果补位。

模型输出被长度截断时，系统丢弃残缺内容，并在可用预算内最多尝试一次要求精简的完整重生成；重试可能产生额外延迟和费用，也无法保证成功。DeepSeek 官方 HTTPS 接口可显式配置 `RESEARCH_MODEL_DEEPSEEK_THINKING=disabled` 或 `enabled`，默认 `default` 不发送该专有字段、不改变服务商默认行为；其他接口不能启用此专有选项。禁用思考可能影响结论质量，详见 [模型截断与思考模式](docs/AGENT_RELIABILITY.md)。

可接入本地兼容推理服务，明确设置 `RESEARCH_MODEL_ALLOW_NO_KEY=true`；硬件需求由所选模型决定。主模型参数不在本项目训练范围内，可训练部分见下方。

Embedding 为可选的独立接口：

```dotenv
RESEARCH_EMBEDDING_BASE_URL=https://你的兼容服务/v1
RESEARCH_EMBEDDING_MODEL=你的向量模型名
RESEARCH_EMBEDDING_API_KEY=你的密钥
```

未配置时使用中英文 BM25 词面检索；配置后使用向量与词面结果的 RRF 融合。Embedding 按模型、地址及文本内容缓存，避免每次重复向量化。主模型密钥与向量模型密钥独立。所有密钥只留在服务端 `.env`，不写入前端、日志或项目备份。

## 使用流程

日常使用从“检索问答”或“资料库”开始：

1. 在当前课题的“资料库”导入资料，或选择已有课题。
2. 在“检索问答”输入问题，点击“检索资料”，查看片段、来源及检索过程。
3. 点击“根据这些结果回答”。后端复用服务器保存的本批候选，不重新召回、融合、重排或补检；生成和引用核验会调用已配置的主模型。
4. 在同一页阅读回答，点击“回答依据”打开原文；展开“实际用于回答的证据”查看实际送入模型的内容。候选最多使用 8 条，论文图片最多 4 页，页面文字最多 3000 字符；引用定位和模型核查均不等于科学结论认证。
5. 修改问题或检索图片会清空本页旧结果。资料变化或检索结果超过 7 天后，需要重新检索。已成功生成的同一批答案会缓存，重复请求不重复调用模型；回答也保存在课题历史中。

新导入的 PDF 按页保留章节路径，并在同页同节内按自然段组织原文。章节跨页时延续标题路径。解析时优先使用与页面正文匹配的书签，也识别常见论文标题和编号。Markdown 和 Word 分别使用 Markdown 标题及 Word 标题样式。BM25 和语义检索给句子级片段打分，命中后返回该句所在的段落上下文，并保留原页、原文和引用位置。历史资料沿用已有的可引用块，在检索时同样按句评分。

“教学与历史工具”收纳文字检索诊断与原有历史问答入口。诊断展示 BM25、向量和 RRF 各路排名，不应用配置的学习排序器或 CrossEncoder；原有独立问答入口仍会重新检索。完整接口与边界见 [API_CONTRACT.md](API_CONTRACT.md)。

以下研究流程通过“高级工具”进入，原有数据和能力继续保留：

1. 创建课题，写明目标和研究范围。
2. 导入 TXT、Markdown、PDF、DOCX 或公共网页；也可搜索论文并保存摘要。
3. 发起调研，选择只读本地资料或允许学术联网，设置来源数量与模型调用预算。联网任务默认最多尝试读取两篇公开 arXiv PDF，其余或获取失败的资料明确作为摘要处理；可用 `RESEARCH_MAX_AUTO_PDFS` 调整上限。
4. 在任务页查看规划、资料检索、证据分析、核验和写作；可设置 0–3 次补检（默认 1 次），查看每轮决策，并支持暂停、取消及检查点恢复。显式多轮时，补检未带回新片段会停止继续补检；这不代表证据已经充分。
5. 在证据页对照原文进行人工审阅。可主动对单条主张的每条引文发起模型复核；该操作会把引文及其所在完整片段发给所配置的模型，最多两次请求并可能产生费用。结果保留独立历史，不覆盖人工审阅；资料或主张变化后旧记录会标记为历史。模型判断不等于科学结论认证，仍需人工检查。DeepSeek 图文问答逐项复核事实，仅显示模型认为受支持的部分；纯文字旧问答仍按整条回答复核。更多限制见 [逐条引用核验](docs/CLAIM_EVIDENCE_AUDIT.md)。
6. 在记忆页确认新结论、修正背景与决策；模型提出的记忆默认待确认，纠正与替代保留审计记录。
7. 在报告页查看引用、修改报告并导出 Markdown、HTML、Word、PDF。手动编辑产生新版本并标记需要复核。
8. 记录真实实验配置和指标；实验方案模式只生成设计建议，不声称实际运行实验。
9. 需要持续跟踪时，设置课题定期更新。只有服务运行且已配置模型时才执行，会使用 API 额度；默认关闭。重启后只补触发一次到期检查，不积压批量付费任务。
10. 在论文对比页选择 2–5 篇课题资料，按方法、数据、指标等维度比较，逐项打开引文核对。模型只看到所选片段，未找到不代表全文没有；不同实验条件下的指标不要直接排名。比较结果保留历史，每次最多两次模型调用（包括重试）。
11. 主导航“检索问答”中的首次检索仍可按预算判断和执行补检；展开检索过程可查看每轮查询与停止原因。“根据这些结果回答”只使用本批候选，不再补检。需要教学对比时展开“教学与历史工具”并打开高级检索诊断；诊断不改变 Agent 的检索配置。
12. 在“设置与备份”中可主动执行模型连接检测；检测只发送固定测试内容，不上传课题资料，最多调用两次，可能产生费用。连接成功只表示接口与本次 JSON 响应可用，不代表问答或引用质量通过评测。

“加载示例”会创建明确标为示例的教学材料，不调用模型、不代表真实研究或性能结果。未配置主模型时，资料管理、本地检索、记忆编辑、实验记录、示例与导出仍能使用；真实调研和问答明确提示配置要求。

## 可以自己训练什么

提供两个训练层次：

- **CPU 轻量排序模型**：v1 使用词面特征；v2 联合词面、语义分数和召回排名，在固定整库候选上训练成对线性排序器，安全 JSON 权重可用于工作台重排。未配置 Embedding 时 v2 仅使用词面与排名信号。
- **可选 CrossEncoder 深度重排训练入口**：使用你选择的预训练骨干和自己的相关性数据，需要单独安装训练依赖；GPU/显存需求取决于骨干、序列长度和批量设置。

数据按查询分组划分训练、验证与测试集，输出基线对照、NDCG/MRR/Recall、划分清单和训练记录。随附数据仅为小型教学样例，不能作为科研效果证明。

旧版训练说明见 [TRAINING.md](docs/TRAINING.md)；v2 整库训练、对照评测和人工标签格式见 [TRAINING_CORPUS.md](docs/TRAINING_CORPUS.md)。项目当前实现、测试范围和交付前仍需验证的事项见 [IMPLEMENTATION_STATUS.md](docs/IMPLEMENTATION_STATUS.md)。

整库训练和评测会在单次运行中复用内存里的词面统计快照，并检查语料和来源是否发生变化；它不是跨进程保存的版本化索引。实验报告可以使用来源组配对 bootstrap 比较两种方法的逐题结果，具体命令和解释边界见 [TRAINING_CORPUS.md](docs/TRAINING_CORPUS.md)。

标注可从固定录制向量生成 BM25 与语义候选并集，候选表及合并数据集均核验数据和向量身份；未知项保持未知。也可在固定候选上运行排序特征消融，分别重训并对照全特征、去语义与去排名；这是重排特征实验，不代表关闭了语义召回。

Agent 支持选择补检策略，并提供基于固定语料和人工事实判断的离线对照工具；模型调用次数和 token 与事实覆盖分别报告。见 [Agent 对照说明](docs/AGENT_EVALUATION.md)。

从零复现训练、消融和评估的离线教学流程见 [排序实验教学操作](docs/TEACHING_WALKTHROUGH.md)。其中的数据和向量均为构造样例，不代表真实实验效果。

2026-10-31 的公开论文检索、长文本向量与 Agent 补检小样本试验见[真实实验记录](docs/EXPERIMENTS_2026-10-31.md)，包含复现路径、失败和结果解释边界。

使用公开专家相关性判断训练排序器、做固定候选消融及 SciFact 外部对照的记录见[真实标注训练实验](docs/EXPERIMENTS_SUPERVISED_2026-10-31.md)。这是一项受标注稀疏、来源相关和数据屏蔽影响的探索，不能直接视为商用效果结论。

同一批冻结排名恢复被屏蔽的既有标签后，两种方法的观察排名发生反转；逐题口径与复现方法见[标签屏蔽敏感性实验](artifacts/trec-label-sensitivity-20261031/README.md)。它是事后分析，不是新的独立测试。

逐条证据判断、人工审阅快照、多轮补检和实验局限的讲解案例见[证据与 Agent 教学提纲](docs/TEACHING_EVIDENCE_AGENT.md)。

QASPER 完整验证集的单论文逐阶段诊断与三个深化方向见[证据丢失诊断](docs/QASPER_STAGE_DIAGNOSTICS.md)。本轮只运行 BM25 与 tokenizer 探针，提供固定候选和证据集合审计，不代表已完成上下文编码、重排或集合选择模型训练。

固定这些候选进行本地预训练 CrossEncoder 对照的协议、逐题续跑与人工高亮句子审计见[QASPER 重排基线](docs/QASPER_RERANK_BASELINE.md)。重排评测是独立离线入口，不会自动修改线上模型配置。

证据集合选择、预算控制及训练候选准备见[QASPER 证据选择实验](docs/QASPER_EVIDENCE_SELECTION.md)。这些是离线开发集探索，未自动启用到线上。

QASPER 文字重排微调、SPIQA 图文 QLoRA、固定候选消融及整页迁移检查的实际结果见[文字与图文重排实验](docs/QASPER_SPIQA_RERANK_STUDY_2026-11-02.md)。微调权重不会自动替换工作台现有模型，报告同时说明了数据泄漏检查、指标和适用边界。

逐项解释重排、负例、证据选择和图文输入分别比较了什么，以及一道真实题目的排序变化，见[重排对照通俗说明](docs/RERANK_ABLATION_EXPLAINED_2026-11-02.md)；继续训练的匹配方案见[文字重排继续微调](docs/QASPER_TEXT_RERANK_CONTINUATION_2026-11-02.md)。

使用 RTX 3050 对照独立编码与 Late Chunking 的实现、结果、失败分析与边界见[科研论文上下文编码实验](docs/QASPER_CONTEXT_EMBEDDING.md)。

逐题退步检查、候选深度对照和训练集选权重的向量融合实验见[上下文检索深化分析](docs/QASPER_CONTEXT_DEEPENING.md)。

固定测试论文的 DeepSeek 配对问答与盲审材料见[端到端问答对照](docs/QASPER_END_TO_END_2026_11_01.md)；本次两组最终上下文相同，不能据此比较检索效果。

相同上下文背后的 16 道差异候选检查见[候选差异分析](docs/QASPER_CANDIDATE_DIFF_2026_11_01.md)。

## 结构

```text
frontend/                 React + TypeScript 工作台与浏览器测试
research_agent/api.py      FastAPI 接口、访问控制与数据隔离
research_agent/workflow.py LangGraph 研究流程与 SQLite 检查点
research_agent/db.py       项目数据、版本和审计
research_agent/documents.py 文档解析与来源定位
research_agent/sources.py  公共网页与学术检索
research_agent/retrieval.py 词面检索与安全 JSON 重排
research_agent/semantic.py 语义向量缓存与混合检索
research_agent/learning/   训练、数据划分与指标评测
tests/                    后端与算法测试
data/                     本机私有运行数据（不提交）
```

## 测试与质量

```powershell
.\.venv\Scripts\python.exe -m pytest --cov=research_agent --cov-report=term-missing
.\.venv\Scripts\python.exe -m ruff check research_agent tests scripts
.\.venv\Scripts\python.exe -m ruff format --check research_agent tests scripts
cd frontend
npm run typecheck
npm test
npm run build
npm run test:e2e
```

浏览器测试需要 Playwright Chromium，并使用独立测试数据目录。外部模型的集成测试使用明确的确定性测试替身，不消耗模型 API；真实 API 效果需要配置后另行评测。项目的已执行验证与限制记录在 [验证报告](docs/VALIDATION.md)。

## 数据与边界

- 数据存在 `data/research.sqlite`，流程检查点存在 `data/checkpoints.sqlite`。备份时停止服务并复制整个 `data/` 目录；界面提供单课题 JSON 导出供查看和迁移（目前无自动导入恢复接口）。
- PDF 支持已有文字层；扫描页可保存并参与视觉检索，但文字检索仍需 OCR，不生成假正文。页码以原 PDF 页序号为准；DOCX 使用段落/表格位置。
- 学术接口可能限流，摘要与全文明确区分。网页导入不能绕过登录、付费墙或网站限制。
- 来源核验检查引用是否能定位；支持关系仍是待复核的模型判断。报告段落与主张的关联不是对全文每一句话的形式化证明。
- 报告审阅后会标记引用变化，旧版本保留原快照。数据库保存用户修改记录；模型不能自动覆盖已确认记忆。
- 默认面向单人本机使用。`RESEARCH_API_TOKEN` 是工作台访问令牌，与模型密钥不同；开放到局域网需设置令牌。多人账号、权限分级和互联网生产托管需要进一步部署配置。
- 搜索和模型调用均有界；模型不能执行任意系统命令。公共网址抓取会阻止私网地址与不安全跳转。

## 参考

- [LangGraph 持久化](https://docs.langchain.com/oss/python/langgraph/persistence)
- [DeepSeek JSON 输出接口](https://api-docs.deepseek.com/guides/json_mode/)
- [Sentence Transformers 检索与重排](https://www.sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html)
