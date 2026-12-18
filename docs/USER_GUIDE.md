# RAG 使用指南

安装和默认启动步骤见[项目首页](../README.md#启动)。本页中的命令从仓库根目录执行。

## 启动方式

本地演示时，双击“启动科研工作台.cmd”。没有 .env 和外部服务配置、且多模态环境及权重齐全时，会启用 MiniLM、ColSmol、SigLIP2、Qwen3-VL-Reranker-2B NF4 和 Qwen3.5-2B。首次查询会加载用到的视觉模型。已有向量服务设置会优先保留。只需启动回答模型时，使用 `.\start_local_answer.ps1 -SkipLocalEmbedding`。

在教学示例中点击“新建对话”，选择“为什么按查询分组？”，按回车。展开“检索详情”查看本次检索方式，再点击回答中的引用编号核对原文。示例资料是虚构的教学笔记，回答和复核由当前模型实际生成。

打开 **http://127.0.0.1:8765**，在“设置与备份”中可查看默认回答模型并测试连接。演示图文问答时，先将包含图表的 PDF 导入资料库，在“检索问答”中直接输入文字问题，按一次回车即可完成检索、重排、生成和引用核查。系统会用文字问题检索 PDF 中的图表，默认隐藏以图搜图入口。回答和复核可以独立于主模型运行。[本地模型与实验记录](LOCAL_VLM_GENERATOR_2026-12-02.md)

已有多模态环境时，可显式运行 `.\start_local_answer.ps1 -Multimodal`。默认上下文为 32K。在这台 4 GB 显卡的演示机上，MiniLM 和 SigLIP2 使用 CPU。

多模态启动时，若首张 NVIDIA 显卡的可用显存为 3200 至 6143 MiB，本地 2B 模型会轮流使用 GPU。ColSmol 查完页面后把权重移回内存，2B 重排器完成排序后卸载。Qwen3.5-2B 随后用 GPU 生成回答和核查引用，空闲约两秒后释放显存。连续提问时会等待上一轮释放显存，重新加载模型也需要时间。其他程序在运行中占用大量显存仍可能造成推理失败。

可用显存低于 3200 MiB 或指定 `-Cpu` 时，回答模型使用 CPU。上述分时模式和 CPU 模式下，2B 回答模型每页使用 384 个图像 token，小字可能较难辨认，可点击引用核对原始 PDF。可用 `-RetrievalDevice cpu` 强制 ColSmol 使用 CPU。通过 `-Checkpoint base` 或 `-Checkpoint v8` 切换回答模型。[多模态检索](MULTIMODAL_RETRIEVAL.md) · [多模态重排](MULTIMODAL_RERANKER.md)

本机需要同时开启 CPU 语义向量服务时，可双击 `启动科研工作台（本地向量）.cmd`；这个快捷入口默认使用 `D:\conda\python.exe`。向量模型初次加载可能需要几十秒和约 1 GB 内存，关闭工作台时会停止由它启动的向量进程。其他机器可以显式指定安装了 `sentence-transformers` 和 PyTorch 的 Python：

```powershell
.\start_with_local_embedding.ps1 -EmbeddingPython C:\你的环境\python.exe
```

工作台访问本机向量服务时自动直连，无需调整系统代理设置。配置远程向量服务时，工作台遵循所在电脑的代理配置。

本地向量和多模态启动方式默认使用长文本 MiniLM。论文标题加 Chunk 正文和用户问题使用同一套编码流程。超长输入会按重叠 Token 窗口编码，合并后做 L2 归一化。单条输入最多 64 个窗口，超限会报错。长文本模式使用独立的模型 ID 和向量索引。用 PowerShell 启动本地向量时可通过 `-LongText:$false` 切回原始短文本模式。

该入口需要本地模型文件，运行时不会自动下载，也不会把论文发给向量模型服务之外的其他向量供应商；服务仅监听 `127.0.0.1`。本地模型为固定版本的 [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)（模型卡标为 Apache-2.0）。权重约 470 MB，未提交进代码仓库；向他人交付时仍需按模型和依赖许可保留相应声明。服务强制 CPU、校验权重哈希、不运行远程自定义代码。已有 `huggingface_hub` 的独立环境可以在项目根目录执行以下命令准备推理文件；把 Python 路径替换成自己的环境：

```powershell
D:\conda\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2', revision='e8f8c211226b894fcb81acc59f3b34ba3efd5f42', local_dir='models/multilingual-minilm-e8f8c211', allow_patterns=['model.safetensors','tokenizer.json','tokenizer_config.json','config.json','modules.json','sentence_bert_config.json','special_tokens_map.json','1_Pooling/config.json','config_sentence_transformers.json'])"
```

模型原始配置最多读取输入的前 **128 个 token（含特殊 token）**，使用原始模式时，超长片段后半部分不会进入语义向量；原文显示与引用仍指向完整保存片段。这个限制会影响召回，尤其是较长论文分块，应在实验中单独评估。普通 `启动科研工作台.cmd` 入口不启动本地向量服务；没有另配 Embedding 时只使用 BM25。

## 模型怎么接

主语言模型使用支持 `chat/completions` 的兼容 API，负责规划、阅读、核验判断和写作。无需在本机加载大型语言模型。配置示例：

```dotenv
RESEARCH_MODEL_BASE_URL=https://api.deepseek.com/v1
RESEARCH_MODEL_NAME=填写服务商提供的准确模型名
RESEARCH_MODEL_API_KEY=填写自己的密钥
RESEARCH_MODEL_JSON_MODE=true
```

模型必须可靠地输出结构化 JSON。若服务商不支持 `response_format`，可以设置 `RESEARCH_MODEL_JSON_MODE=false`；程序仍严格校验结果。模型输出被截断、引用不存在、接口出错都会明确报错或降级为证据不足，不用虚构结果补位。

模型输出被长度截断时，系统丢弃残缺内容，并在可用预算内最多尝试一次要求精简的完整重生成；重试可能产生额外延迟和费用，也无法保证成功。DeepSeek 官方 HTTPS 接口可显式配置 `RESEARCH_MODEL_DEEPSEEK_THINKING=disabled` 或 `enabled`，默认 `default` 不发送该专有字段、不改变服务商默认行为；其他接口不能启用此专有选项。禁用思考可能影响结论质量，详见 [模型截断与思考模式](AGENT_RELIABILITY.md)。

可接入本地兼容推理服务，明确设置 `RESEARCH_MODEL_ALLOW_NO_KEY=true`；硬件需求由所选模型决定。训练、微调和评测入口见[文档目录](README.md#训练与评测)。

Embedding 为可选的独立接口：

```dotenv
RESEARCH_EMBEDDING_BASE_URL=https://你的兼容服务/v1
RESEARCH_EMBEDDING_MODEL=你的向量模型名
RESEARCH_EMBEDDING_API_KEY=你的密钥
```

所有资料导入时都会为 Chunk 建立 BM25 倒排索引。启用 Embedding 后，系统还会把每个 Chunk 的论文标题和完整正文一起编码，将向量按 Chunk ID 存入 `data/research.sqlite`。查询时用 SQLite 的 `sqlite-vec` 扩展计算余弦相似度，再按 Chunk ID 做 RRF 融合，得到参加图文融合的文字候选。

已有资料在服务启动时补建倒排索引，首次语义检索时补齐缺失的 Chunk 向量。向量建好后，同一模型下重复检索只编码新问题。配置外部 Embedding 服务时，系统会将要编码的论文标题、Chunk 正文和问题发送给该服务。主模型和向量服务的密钥在服务端 `.env` 分别设置。

## 使用流程

日常使用从“检索问答”或“资料库”开始：

1. 在当前课题的“资料库”导入资料，或选择已有课题。
2. 在“检索问答”输入问题，也可点击“课题问题”填入当前课题的预设问题。按回车或点击“提问”，展开“检索详情”查看实际使用的检索方式与重排结果。
3. 配置好回答模型且找到证据时，系统自动复用本次检索结果生成回答并核验引用。生成失败时可点击“重试回答”。
4. 在同一页阅读回答，点击“回答依据”打开原文。展开“实际用于回答的证据”可查看送入模型的内容。候选按排序最多使用 8 条。如果 8 条都是 PDF 页面，支持图像输入的模型会收到 8 张原页。每页的图片和可用文字合计为一条证据，单页文字最多 3000 字符。引用定位和模型核查均不等于科学结论认证。
5. 修改问题会清空本页旧结果。资料变化或检索结果超过 7 天后，需要重新检索。已成功生成的同一批答案会缓存，重复请求不重复调用模型；回答也保存在课题历史中。

新导入的 PDF 按页保留章节路径，并在同页同节内按自然段组织原文。章节跨页时延续标题路径。解析时优先使用与页面正文匹配的书签，也识别常见论文标题和编号。Markdown 和 Word 分别使用 Markdown 标题及 Word 标题样式。BM25 和语义检索都给整块 Chunk 打分。结果按 Chunk ID 取回原文、原页和引用位置。历史资料沿用已有 Chunk 及其编号。

“历史问答”可查看已保存的回答和引用。“更多工具”可打开检索诊断，查看 BM25、向量和 RRF 各路排名。完整接口见 [API 文档](../API_CONTRACT.md)。

## 设置与备份

连接检测发送固定测试内容。课题备份包含已保存的资料、问答及历史记录，可选择是否随备份下载 PDF 原件。

“载入教学示例”会创建带有明确标签的演示课题。资料管理、本地检索和备份可以独立使用。生成回答需要配置回答模型。

## 数据与边界

- 课题数据保存在 `data/research.sqlite`。先前版本创建的 `data/checkpoints.sqlite` 属于历史文件。备份时停止服务并复制整个 `data/` 目录；界面提供单课题 JSON 导出供查看和迁移（目前无自动导入恢复接口）。
- 新导入的 PDF 需要包含可提取的文字层。论文中的图片页仍按原页保留，可参与视觉检索。页码以原 PDF 页序号为准，DOCX 使用段落或表格位置。
- 学术接口可能限流，摘要与全文明确区分。网页导入不能绕过登录、付费墙或网站限制。
- 来源核验检查引用是否能定位；支持关系仍是待复核的模型判断。报告段落与主张的关联不是对全文每一句话的形式化证明。
- 报告审阅后会标记引用变化，旧版本保留原快照。数据库保存用户修改记录；模型不能自动覆盖已确认记忆。
- 默认面向单人本机使用。`RESEARCH_API_TOKEN` 是工作台访问令牌，与模型密钥不同；开放到局域网需设置令牌。多人账号、权限分级和互联网生产托管需要进一步部署配置。
- 搜索和模型调用均有界；模型不能执行任意系统命令。公共网址抓取会阻止私网地址与不安全跳转。
