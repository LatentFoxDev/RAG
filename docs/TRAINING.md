# 检索排序训练

本页第 1–4 节保留兼容的 **v1 六维词面模型/标注候选池实验**。新增的 **v2 十三维联合模型与整库对照评测已实现**，操作步骤见 [整库训练与评测](TRAINING_CORPUS.md)：从完整语料生成候选，共用训练与线上特征，支持来源隔离、未标注状态、可复现向量记录。旧模型无需迁移或覆盖。

工作台默认使用 CPU BM25。中文使用单字与相邻双字，英文等使用规范化单词；不下载分词词典或模型。这种分词可处理 `GPU训练` 等中英混排，但本地基线不是语义检索，不能可靠解决同义词、指代或跨语言问题。配置独立 Embedding API 后，可启用下文的语义与词面混合检索。

你可以训练一个小型成对偏好线性排序模型，并用安全 JSON 权重替换默认排序分数。所有返回结果继续使用已保存片段的原始 `id`、`document_id`、`text` 和 `locator`。排序分数不是事实置信度，模型也不会补写缺失的证据。纯 BM25 模式不返回没有词面匹配的片段；混合检索可返回词面不匹配的语义候选。损坏或不兼容的已配置模型会报错，不会伪装成加载成功。

## 1. 准备自己的相关性标注

数据为 UTF-8 JSONL，每行一个 JSON 对象。支持下面两种格式，文件内可以并存，但一行不能混用。

**逐候选打分：**`query`、`text`、`label` 必填。`label` 取 0 至 3：0 为不相关，正数为不同相关程度；需要为自己的任务明确标注规则。

```json
{"query":"写时复制减少了哪些开销","query_id":"cow-001","text":"父子进程先共享物理页，写入时才复制。","title":"教材段落","label":2,"metadata":{"document_id":"book-1","annotator":"human"}}
{"query":"写时复制减少了哪些开销","query_id":"cow-001","text":"下面列举几种文件系统。","title":"教材段落","label":0,"metadata":{"document_id":"book-2","annotator":"human"}}
```

**正负成对：**`positive`、`negative` 可以是字符串，也可以是带 `text`、可选 `title`、`id`、`metadata` 的对象；分别转为 1 和 0。

```json
{"query":"如何检查引用","query_id":"citation-001","positive":{"text":"对照保存的来源核实引文。","title":"引用核验"},"negative":"引用一词出现在这里，但此段并未说明检查方法。","metadata":{"annotator":"human"}}
```

`metadata` 只用于数据记录，不成为训练特征；如有教学数据应标记 `{"toy":true}`。不要把模型自行生成的回答当作可靠相关性标签，也不要将训练示例直接当成研究证据。每个问题至少应有两个不同相关性等级的候选。每个问题最多 200 个候选，单文件最多 32 MiB；较大数据先分层抽样。

仅上面两个问题不足以训练：自动划分至少需要 **3 个独立问题组**，实际评估应准备远多于 3 组，并覆盖真实提问方式与困难负例。这里没有用最小组数暗示统计可信度。

## 2. 防止问题泄漏

- 默认按规范化问题分组（Unicode NFKC、大小写及空白统一），固定 seed 后划分约 60%/20%/20% 的 train/val/test；至少各留一组，舍入会改变小数据的比例。
- 同一个 `query_id` 的改写问题也会放在同一组；相同问题即使填了不同 `query_id` 也不会被拆开。
- 可在**所有行**明确填 `"split":"train"`、`"val"` 或 `"test"`。同一问题组跨集、部分行缺 split、缺少任一集合都会报错。
- 同一问题/文本/标题的重复标注会去重；标签或 split 冲突会报错。每个问题候选 id 必须唯一。
- 按问题隔离不能自动保证按论文、作者、主题或时间隔离。报告会提示跨集重复文本；若要声明对新论文/新领域泛化，请先按来源或主题制定独立划分，再明确填写 split。`query_id` 可将同源问题绑定为一组。

训练只读取 train 标签拟合权重；`C` 的选择只使用 val 的 NDCG，再比较 MRR。test 在参数选定后评估，不参加选择。反复看 test 后改数据或参数同样会泄漏，应另留最终测试集。

## 3. 运行 CPU 训练

在项目根目录，先按项目 README 安装普通依赖。Windows PowerShell 示例：

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning --data examples/training/toy_pairs.jsonl --output artifacts/training/toy-run-001 --seed 42 --k 3
```

**这份 toy 数据完全人工编写，正负例具有刻意设计的表面模式。它只验证训练流程，任何高指标都不是检索能力或优于 BM25 的证据。**正式训练把 `--data` 换为自己的标注文件。

可选参数：`--val-fraction 0.2 --test-fraction 0.2 --c 0.1 1 10 --max-pairs-per-query 512`。输出目录必须尚不存在，避免覆盖训练记录。Linux 的解释器路径可用 `.venv/bin/python`。

方法是对同一问题的不同相关性候选构造特征差，训练带 L2 正则的 logistic regression；正反差向量成对加入，平衡方向，不拟合截距。特征为 `log(1+BM25)`、问题词覆盖率、候选词精度、标题覆盖率、完整短语匹配及文本长度对数。IDF 仅由该问题的候选集合计算，不从验证/测试问题学习共享统计；线上候选规模或分布变化仍可能使分数漂移。

输出：

- `model.json`：固定版本、固定特征顺序、有限数值权重及训练元数据；不使用 pickle/joblib，也不执行模型携带的代码。
- `training_report.json`：数据 SHA-256、seed、版本、组划分摘要、候选参数、基线对照、限制说明。

报告给出每个集合的 BM25/模型 **NDCG@k、MRR@k、Recall@k**，按问题取宏平均；NDCG 增益为 `2^label-1`，MRR/Recall 把 `label>0` 当作相关。这些指标衡量标注候选池内的排序，不是完整文献库的召回率；没有词面匹配的相关候选按漏检计。仅有两个候选时 `k>=2` 的 Recall 通常缺乏区分度，因此应同时查看较小 k 并扩充候选池。

Python 加载接口：

```python
from research_agent.retrieval import rank_chunks

results = rank_chunks(
    query="你的研究问题",
    chunks=stored_chunks,  # 已保存且属于当前项目的来源片段
    limit=8,
    ranker_path="artifacts/training/toy-run-001/model.json",
)
```

部署时设置 `RESEARCH_RANKER_PATH=artifacts/training/toy-run-001/model.json` 并重启。可以使用绝对路径或项目根目录相对路径。该配置在工作台的纯 BM25 路径和离线实验中使用，主文字混合检索使用 BGE。小模型学习的是词面特征偏好，不是事实验证器，也不是大模型微调。

## 4. 可选 Embedding API 与混合检索

服务端配置独立的 `RESEARCH_EMBEDDING_BASE_URL`、`RESEARCH_EMBEDDING_MODEL`、`RESEARCH_EMBEDDING_API_KEY`。例如 base URL 指向兼容接口的 `/v1` 根，客户端会请求其 `/embeddings`。该配置与回答大模型分开；兼容服务可以在本地运行，不要求使用特定供应商。没有配置时不创建向量缓存、不发出向量请求。

线上在导入后编码论文标题与 Chunk 正文，并把向量写入 SQLite。旧资料或写入失败的批次在后续查询时补建。索引就绪后只需把查询发给 Embedding 服务。离线实验工具继续使用 JSON 缓存。向量请求的计费和数据处理取决于该服务；本模块不把它计入工作流的回答模型调用次数。

`AsyncEmbeddingClient(base_url, model, api_key)` 发送带 `model`、`input`、`encoding_format="float"` 的请求，要求返回 `data:[{"index":0,"embedding":[...]}]`。它校验向量数量、索引、维度、NaN/Infinity 与零向量，拒绝跳转及带认证信息的 URL。外部服务失败会明确报错，不会伪造结果或悄悄声明语义检索已成功。

`await hybrid_retrieve(query, chunks, client, limit, cache_dir, ranker_path=None)` 使用归一化向量点积求余弦分数，取正相似度候选与 BM25 排名分别前 100 项，按 RRF `1/(60+rank)` 等权融合。相似度为正并不保证内容相关，仍需核验引用和论断。

缓存使用 endpoint + 模型名 + 完整文本 SHA-256 的联合摘要，文件为有限尺寸的 JSON；不包含 API key 或原始文本。不同模型/endpoint 隔离，向量维度不匹配或损坏文件会报错。缓存不代表匿名化：向量可能泄露信息，应按原始项目资料权限管理。若服务端在相同模型名下更新权重，应清理对应缓存或使用新的版本名。

配置 **v1** 线性 ranker 后，会重排融合前 `max(20, 4*limit)` 的候选（候选并集最多 200 个），保留语义召回的片段。v1 训练特征仍是词面特征，原训练报告只验证词面候选池，不能据此宣称混合检索效果。新增 v2 固定召回/重排参数，加入语义与排名特征；配套整库评测可在同一语料上输出 BM25、纯向量、RRF、RRF+ranker 四组结果，详见 [整库训练与评测](TRAINING_CORPUS.md)。两个入口都不自动测量最终回答的引用质量。

## 5. 可选 GPU CrossEncoder 微调

此入口独立于默认应用，不会在服务启动或 CPU 训练时下载模型。先安装可选依赖：

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[training]"
```

用已有本地 backbone（默认 `local_files_only=True`）：

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.cross_encoder --data my_labels.jsonl --output data/training/cross-001 --model D:/models/my-backbone --device cuda --epochs 1 --batch-size 8 --max-length 256
```

只有你显式加入 `--allow-download`，`--model` 才可指定 Hugging Face 模型 ID 并访问网络。没有默认大模型名称；请自行选择具备对应语言能力、许可合适且有 safetensors 权重的 backbone。禁止远程自定义代码加载。脚本使用 Sentence Transformers 的 `CrossEncoderTrainer` 和二元交叉熵，把 `label>0` 转为训练正例；排序评估仍保留原始分级标签。

参数固定后训练指定 epoch，验证集用于监测 loss；测试集只用于最终排名评估。保存 safetensors 模型和训练报告，关闭在线实验跟踪与 Hub 上传。默认不保存优化器 pickle 状态，因此此入口不提供精确恢复训练。CPU 也能显式运行，但耗时由模型与数据决定；CUDA 需另行准备匹配驱动的 PyTorch。

显存、耗时和效果取决于 backbone、文本长度、batch size、精度及数据量，不能承诺统一的最低显存或效果。GPU 固定 seed 也不保证跨设备逐位一致。**该可选入口未在默认 CPU 交付检查中进行真实 GPU 训练**；用户需用自己的硬件和模型验证。

## 6. 将训练后的 CrossEncoder 接回工作台

`model/` 是 CrossEncoder checkpoint，**不能填入 JSON 的 RESEARCH_RANKER_PATH**。设置专用配置并重启服务：

```powershell
$env:RESEARCH_CROSS_ENCODER_PATH = "data/training/cross-001/model"
$env:RESEARCH_CROSS_ENCODER_DEVICE = "cpu"
.\.venv\Scripts\python.exe -m research_agent.cli
```

也可将这两个字段写入项目 `.env`。使用 GPU 时明确将设备改为 `cuda`（底层适配也支持 `cuda:0`）；所需依赖与驱动同上一节。可同时使用 Embedding API 召回与本地 CrossEncoder 重排，后者只处理已召回候选；没有向量服务且 BM25 未召回的同义表述，不能靠重排凭空补回。

适配接口：

```python
from research_agent.neural_ranker import rerank_local

results = rerank_local(question, retrieved_chunks, "data/training/cross-001/model", limit=8, device="cpu")
```

服务端通过 `asyncio.to_thread` 调用，以免阻塞异步请求。加载是惰性的：没有候选不加载模型。只读本地 `config.json` 与 safetensors checkpoint，强制 `local_files_only=True`、`trust_remote_code=False`，不会使用模型名触发下载或读取 pickle 权重。同一路径/设备/文件时间戳复用缓存，最多缓存两个模型；同一模型的并发推理会串行化。更改模型后重启服务是最直接的更新方式。

每次最多 100 个候选，问题最多 4000 字符，单片段最多 20000 字符，总候选文本最多 500000 字符；模型输入最多 512 token，若模型或已保存 tokenizer 的限制更小则遵从较小值，长内容会由 tokenizer 截断。原始证据文本和定位保持不变。输出必须是与候选一一对应的一维有限分数，格式错误或推理失败会明确报错。

本地推理适配用离线 mock 验证排序、来源保持、加载参数、缓存隔离与异常处理；这不等于真实 GPU、任意 backbone 或效果验证。正式使用前请对选定模型执行自己的小批量预测与独立测试集评估，并记录延迟与内存/显存。训练报告中的 toy 指标不能替代这一验证。

接口依据：[Sentence Transformers 训练文档](https://www.sbert.net/docs/cross_encoder/training_overview.html)、[CrossEncoderTrainer](https://www.sbert.net/docs/package_reference/cross_encoder/trainer.html)、[BinaryCrossEntropyLoss](https://www.sbert.net/docs/package_reference/cross_encoder/losses.html)，核验日期 2026-10-28。
