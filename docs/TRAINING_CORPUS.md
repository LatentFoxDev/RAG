# 整库训练与评测（已实现）

本入口解决旧 v1 实验只在人工标注候选池计算 IDF 和排序的问题。现在每个问题从**完整、固定的语料库**产生真实候选，再读取人工标签计算指标或训练；未召回的正例不会被补进训练池。底层候选、特征和排序函数与工作台共用。默认 CPU 与本地词面检索可运行，语义分支需要显式配置 Embedding 服务或已有向量记录；不依赖回答大模型，不自动下载模型。

这里实现的是可复现检索实验，不是已取得真实数据效果。自动化测试中的 `toy` 语料和 `test_fixture` 向量只验证流程、错误处理及一致性，不能用于简历中的性能提升结论。

## 数据与划分

准备独立目录，包含 `corpus.jsonl`、`queries.jsonl`、`qrels.jsonl`，可选 `dataset.json`。每个文件最多 64 MiB；当前是内存精确检索，没有 ANN 向量索引，大库应另行验证内存与延迟。

`corpus.jsonl` 每行保存一个实际片段，所有来源字段必填且 `id` 全库唯一：

```json
{"id":"paper-a-c1","document_id":"paper-a-v1","source_group":"paper-a","title":"论文标题","text":"实际保存的原文，不是生成的摘要标签。","locator":"第 3 页，第 2 段"}
```

`source_group` 可选，默认 `document_id`。同一 document 的片段缺少该字段时会继承其余片段已知的 family；同一 document 显式填了不同 family 则报错，不能用此字段拆开同文档。正例同时绑定 document 与 family。同论文不同版本、预印本与正式发表版应人工使用相同 `source_group`。保留真实来源与访问许可，不把训练样例导入工作台作为真实证据。本命令不读取或改写应用数据库；数据集是显式导出的固定快照。

`queries.jsonl` 每行一个问题，`query_id` 唯一，`split` 必须显式为 `train`、`val` 或 `test`：

```json
{"query_id":"q-a","query":"论文在什么条件下报告加速？","split":"train","group_id":"paper-a-question-1","source_groups":["paper-a"],"language":"zh->en","answerability":"answerable"}
```

问题最多 3000 字符。可选 `group_id` 绑定改写，`source_groups` 绑定主题或来源家族，`language` 为自定切片标签（例如 `zh`、`en`、`zh->en`）；它不会自动翻译或证明跨语言能力。`answerability` 可选 `answerable`、`unanswerable`、`unknown`，默认 `unknown`。无答案问题允许存在，但与正相关标注同时出现会报错。

`qrels.jsonl` 不包含候选文本，只关联问题与完整语料中的片段：

```json
{"query_id":"q-a","chunk_id":"paper-a-c1","label":3}
{"query_id":"q-a","chunk_id":"paper-b-c4","label":0}
{"query_id":"q-a","chunk_id":"paper-c-c2","label":null}
```

上例的其他片段必须真实存在于 `corpus.jsonl`。`0` 是人工确认不相关，`1..3` 是任务约定的相关程度，`null` 或缺少该问题/片段的标注记录表示**未知**。必须保留 `label` 字段；同对重复标注报错，先人工裁决。训练不会把未知转成负例。

`dataset.json` 示例：

```json
{"kind":"real","description":"本组手工审阅的论文检索数据","annotation_version":"v1","annotators":"组内编号"}
```

`kind` 只能为 `real`、`toy`、`unverified`；缺文件为 `unverified`。这是数据提供者声明，不是系统自动核实的真实性证明。不要存 API key 等秘密。

### 制作人工标注候选

可以从固定整库导出某个划分的 BM25 候选，人工查看问题与原文后仅修改 JSON 中的 `label`：

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.annotation export --dataset my_dataset --split train --limit 10 --output artifacts\annotation-sheet.json
.\.venv\Scripts\python.exe -m research_agent.learning.annotation merge --dataset my_dataset --sheet artifacts\annotation-sheet.json --output artifacts\labeled-dataset-v1
```

`null` 是未知，`0` 是人工确认不相关，`1` 至 `3` 是人工判断的相关等级。合并重新计算数据及候选，检查问题、来源、片段、排名和指纹，不允许覆盖已有非空标签或现有输出，并重新执行跨划分泄漏检查。新数据集不会修改原目录。默认导出仅使用 BM25；真实标注应扩大候选池并检查漏召回，不能把候选外的片段视为负例，也不应反复使用测试集调参。

如已从真实模型或测试替身生成全语料与全部问题的向量缓存，可显式冻结向量并导出 BM25 与语义各路 Top-N 的去重并集；`--kind` 由使用者声明，并非系统验证其来源：

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.bundle_cache --dataset my_dataset --cache-dir artifacts\your-evaluation\embedding_cache --endpoint http://127.0.0.1:8910/v1/embeddings --model your-versioned-model --kind recorded --output artifacts\frozen-vectors.json
.\.venv\Scripts\python.exe -m research_agent.learning.annotation export --dataset my_dataset --split train --limit 10 --embedding-bundle artifacts\frozen-vectors.json --output artifacts\union-sheet.json
.\.venv\Scripts\python.exe -m research_agent.learning.annotation merge --dataset my_dataset --sheet artifacts\union-sheet.json --embedding-bundle artifacts\frozen-vectors.json --output artifacts\labeled-union-v1
```

向量必须全部存在且身份、维度一致，缺项不会联网补全；向量记录不得包含密钥，但向量仍可能泄露资料信息。导出表只允许修改标签，合并时重算候选、核验数据与向量指纹，并将标注来源清单写入新目录。多路并集也不能覆盖所有可能相关片段，未召回不等于不相关。

载入时把下列关系合并为同组：规范化后的相同问题、显式 `group_id`、显式 `source_groups`、正相关证据的 `source_group/document_id`、规范化正文完全相同的正证据。任一组跨 train/val/test 会拒绝；共同的负例不强制合组。来源的不同改写仍需人工设置家族，系统不能自动识别所有同源文本。

所有问题均检索同一完整语料，**隔离的是标签与来源相关的问题组**；这不等于从未见过测试文档的归纳泛化实验。对新论文、领域或时间的泛化结论需要另设语料和实验协议。先冻结测试集，再选择训练参数；不要反复依据测试结果改数据。

## CPU 训练与四组对照

在项目根目录执行，输出目录必须尚不存在：

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.evaluate_corpus --dataset my_dataset --output artifacts/eval-001 --split test --k 10
.\.venv\Scripts\python.exe -m research_agent.learning.train_joint --dataset my_dataset --output artifacts/joint-001 --seed 42 --k 10
```

不提供向量配置时不会发网络请求或创建向量缓存，输出 BM25 与训练后的词面/排名联合模型；向量/RRF 对照明确列为未启用。这种模型的语义相关特征恒为零，不能叫作已验证的语义模型。

要启用真实语义分支，两个命令均显式增加 `--embedding-url` 与 `--embedding-model`，例如 URL 指向已准备好的兼容 `/v1` 服务。key 只从进程环境 `RESEARCH_EMBEDDING_API_KEY` 读取，不写命令行，不自动载入应用 `.env`。无认证的本地服务可留空；远程服务是否收费由其决定。第一次运行会发送问题与全库的“标题 + 换行 + 原文”；配置前确认数据可发往该服务。返回失败会终止，不静默替换结果。

```powershell
# 按自己的服务填写；不在命令或文档中写入真实 key。
.\.venv\Scripts\python.exe -m research_agent.learning.train_joint --dataset my_dataset --output artifacts/joint-semantic-001 --embedding-url http://127.0.0.1:8000/v1 --embedding-model your-versioned-model --seed 42 --k 10
.\.venv\Scripts\python.exe -m research_agent.learning.evaluate_corpus --dataset my_dataset --output artifacts/eval-semantic-001 --embedding-url http://127.0.0.1:8000/v1 --embedding-model your-versioned-model --ranker artifacts/joint-semantic-001/model.json --split test --k 10
```

语义分支输出同一语料、同一查询、同一 k 下的 BM25、纯向量、RRF、RRF+线性重排。没有模型时不显示线性组。向量只取正余弦的候选，BM25 只取正分候选；RRF 合并两路。跨语言效果取决于所选 Embedding 与真实标注，不能从中文切词或接口成功推出。

默认 `--candidate-limit 100 --rrf-k 60 --rerank-limit 40`：各路最多 100，融合并集最多 200，固定重排前 40。`--k` 只控制展示与评测，不改变 v2 重排范围。`--candidate-limit` 范围 1–100，`--rerank-limit` 1–200，`--rrf-k` 1–1000。重排数小于 k 时最多返回重排数，不补回未打分结果。评测 v2 必须与模型中记录的配置完全一致，否则拒绝。

评测旧 v1 也支持 `--ranker`，但 candidate_limit/rrf_k 必须保持线上默认 100/60。v1 混合重排沿用 `max(20,4*k)`（最多 200），并在截取的融合候选池重新计算六维词面统计，保持旧版行为；纯词面 v1 则用整库统计对全部词面命中的片段评分。传入的 rerank_limit 不覆盖旧行为。报告 `linear_policy` 单独记录实际版本、重排上限与统计范围，避免把旧模型当作 v2 实验。

## 特征与训练—线上一致性

v2 的固定 13 维依次为：

1. 原有六维：`log_bm25`、`query_coverage`、`document_precision`、`title_coverage`、`exact_phrase`、`log_document_length`。
2. 语义：`semantic_cosine`、`has_semantic`（向量分支是否存在）。
3. 召回排名：`bm25_rr`、`semantic_rr`（各自 `1/(rrf_k+rank)`）、`rrf_score`（二者和）、`bm25_hit`、`semantic_hit`。

v2 的所有片段参与 BM25 的 DF/平均长度统计，随后才截取召回候选，训练不从标签子集重算 IDF。语义只在已配置时产生，缺一路排名用 0 和命中标记区分。v2 训练、评测和线上依次共用 `semantic.retrieve_pool` → `retrieval.candidate_pool` → `retrieval.rank_pool`，结果保留原片段 ID、来源和原文。v1 兼容分支明确使用上一节的旧统计口径，不冒充训练—线上统计一致的 v2。

训练在每个问题真实进入固定重排范围的**已标注候选**之间构造成对特征差，仅不同等级构造偏好。正差/反差分别标 1/0，训练无截距、L2 正则的 logistic regression；同问题所有差向量的样本权重和为 1，避免候选多的问题支配训练。每题最多随机采样 `--max-pairs-per-query 512` 个偏好对（上限 10000），seed 固定。没有可区分偏好时该题跳过并记录，全部不可训练则报错；不注入未召回正例。

候选 `--c 0.1 1 10` 只在 train 拟合，按 val 的 NDCG、MRR、较小 C 顺序选择。test 在选择后评估；验证集没有已知相关证据则不能选参。这里训练的是轻量排序器，不是 Embedding 微调、大模型微调或事实核验模型。13 维中部分特征相关，线性权重不能当作因果解释；需要对照实验判断增益。

模型仍用受限 JSON，v1 六维和 v2 十三维按版本分别校验，旧模型和旧 CLI 不变。v2 保存特征版本、各路/重排参数、Embedding endpoint 与模型名、数据指纹。工作台仍只需配置 `RESEARCH_RANKER_PATH`；语义 v2 必须同时配置**相同** Embedding endpoint/模型，指纹不匹配会报错。v2 词面模型也不会偷偷使用后来启用的向量服务，需重新训练或切回对应配置。

指纹校验的是配置，不是远程权重的密码学证明。同名服务变更权重无法自动识别；服务应使用版本化模型名，变更后清理对应缓存并重新评测。语料变化不会被模型禁止，但 IDF/分布可能变化，应重新跑固定测试与新语料评测。离线评测输入会在运行结束重新计算指纹，文件中途改变时不定稿。

## 输出与指标解释

整库评测在同一次运行中建立并复用内存词面及文档向量快照，快照绑定语料记录、顺序、向量客户端身份及缓存位置，变更后拒绝复用；训练的训练／验证／测试阶段也在同一运行中复用文档向量，但不提前读取测试标签参与选参。快照建立耗时计入首个查询；这不是可持久化、版本化的在线索引。相同输入下它不改变原有特征和排序规则。

真实 Embedding API 的重复实验可显式通过 `--cache-dir` 复用已有向量缓存；默认仍使用新实验目录内的缓存。缓存按地址、模型和内容识别，但无法检测服务端以相同名称更换模型权重；变更时应使用新模型名或新缓存。为避免不同离线 bundle 同名导致混用，`--embedding-bundle` 不允许使用外部缓存目录。缓存包含向量，可能泄露原始资料信息。

已有同一评测报告包含两种方法时，可以对来源组进行配对 bootstrap，例如：

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.compare_bootstrap artifacts\your-evaluation\evaluation_report.json --baseline bm25 --candidate rrf --metric ndcg@10 --seed 42 --samples 2000 --output artifacts\paired-comparison.json
```

命令检查两种方法的问题、组、划分、正例数及 k，先对组内查询求均值，再对来源组有放回重采样，输出候选减基线的组宏平均差、百分位区间和报告哈希。输出文件必须不存在。区间不能消除未标注偏差，组数较少或相关、反复比较时尤其不可靠；它不是效果改善、因果关系或跨领域泛化的证明。

训练输出 `model.json`、`training_report.json`、`features.jsonl`；评测输出 `evaluation_report.json`。语义运行另有按文本内容寻址的 `embedding_cache/`。已有目录不会覆盖，失败时保留当前目录供排查，重试换新目录。

- 报告记录完整数据/语料哈希、分组与划分、配置、seed、选参、Python/库版本、关键源码 SHA-256、向量来源声明及逐查询排名。特征追踪保存每个实际候选的 13 维数值、ID 与标签，便于核对线上分数，不含 API key。
- NDCG 用 `2^label-1` 增益；MRR/Recall 把 `label>0` 作为相关。分母包括完整语料中该问题的**全部已知正例**，未召回正例会降低召回率。
- 未标注结果保留排名位置，在 pooled NDCG/MRR 中按零增益估计，但不改为负标签。同时报告 `judged_at_k`（前 k 位置中已标注数量 / k，缺结果的位置也占分母）、未标注返回数量及候选已知相关召回。标注不完整时这些指标不是全体真实相关性的无偏估计。
- 没有已知正例的问题保留逐题结果，不计入排序宏平均；报告排除数量。这里不生成答案，**不衡量无答案拒答、事实支持或引用正确率**。
- 同时给查询宏平均、来源/改写组宏平均、语言切片。分组宏平均先在组内平均，再对组等权平均，避免一个来源的多条改写压过其他来源；选参当前仍按查询宏平均。
- `retrieval_seconds_per_query` 只测共享候选和特征构建，包含当次 API/缓存开销；不含回答生成、全部排序时间，也不能当作各检索方法的独立延迟比较。首次与热缓存混合，应另设计计时协议；本脚本不统计供应商实际费用。

### 联合排序特征消融

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.ablation --dataset my_dataset --embedding-bundle artifacts\frozen-vectors.json --output artifacts\ablation-001 --k 10
.\.venv\Scripts\python.exe -m research_agent.learning.compare_bootstrap artifacts\ablation-001\ablation_report.json --baseline full --candidate without_semantic --metric ndcg@10 --output artifacts\ablation-comparison.json
```

同一混合召回候选下分别重训全特征、去语义、去排名三组；验证集各自选择正则参数，全部冻结后才评测测试集。去语义同时去掉含语义排名的 RRF 分数，去排名保留语义相似度。**这是重排特征消融，不是关闭向量召回**；输出实验报告，不生成可部署权重。报告记录测试候选及指纹，组间比较会核对配置与候选。消融需要用户事先冻结数据和方案，toy 或测试向量的指标不能证明效果。

可以对已完成的消融报告作候选上界诊断：

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.candidate_oracle --dataset my_dataset --report artifacts\ablation-001\ablation_report.json --output artifacts\candidate-oracle-001.json
```

工具校验数据、候选池、重排范围、各方法排名及标签，并用测试题的已知相关性把固定候选排成理想顺序，给出候选下的已知标签指标上限及与各模型的差距。上界本身使用测试标签，**只能用于事后定位问题，不能部署或作为模型实测效果**；未标注仍然未知，按零增益估算的上限不是真实相关性的上限。利用它反复调参会污染测试集；解释结果应区分候选阶段没召回和进入候选但未排到前列。

要正式报告提升，先人工标注各方法合并池的未知项、锁定数据与配置，再检查失败案例与语言切片。当前仍没有自动查询改写、CrossEncoder 整库对照或真实答案质量的自动裁判。

## 不联网复现已记录向量

两个新 CLI 支持 `--embedding-bundle vectors.json`，不能同时提供真实 API 配置。记录格式如下，键为**准确输入文本的 UTF-8 SHA-256**：问题本身，以及每个片段的 `title + "\n" + text`。

```json
{"kind":"recorded","endpoint":"https://your-provider.example/v1/embeddings","model":"your-versioned-model","vectors":{"64位文本SHA256":[0.1,0.2]}}
```

这是格式说明，不是可直接运行的数据。真实记录用 `kind=recorded`；人工向量必须用 `test_fixture`。向量应非零、有限且维度一致，载入时归一化。记录缺少任一请求文本会明确报错，绝不补造向量。向量文件的整体哈希进入报告；声明由提供者负责。

真实运行的缓存已保存 endpoint、model、text_sha256、embedding，可把**同次运行且同配置**的这些字段合并为记录，再在新输出目录回放。无需原始文本或 key 即可合并，但向量仍可能泄露资料，应按原始资料权限保管。外部模型/硬件变化会影响真实向量；固定记录、数据、seed、代码与依赖能复核本地排序实验，不能保证任意平台浮点逐位一致。

## 本轮验证边界

自动测试覆盖真实 CPU 拟合/保存/加载、固定 seed 重复实验、测试标签不参与选参、来源与改写泄漏、未知标签、完整语料漏召回、线上/离线特征与分数一致、旧 v1 兼容、Embedding 配置失配和 CLI。测试只使用临时目录与明确的人工向量/模拟 HTTP 响应；没有发起真实付费模型调用，没有宣称 GPU 或真实跨语言效果，也不改动用户数据库、旧模型及已有实验目录。
