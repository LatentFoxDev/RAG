# 固定候选证据集合选择与训练候选准备

日期：2026-11-01。所有实验均为离线开发集分析，未修改线上配置、调用 DeepSeek 或微调模型。完整保留负面结果，不因单项段落指标提高就替换线上策略。

## 实验设计

复用上一轮 1,005 道 QASPER 验证题的 BM25 候选池和真实 CrossEncoder 分数，不增加候选、不补入池外原文。方法只接收原文、来源、段落位置和已冻结分数，选择完成后才读取标注。四种方法在运行前固定：

| 方法 | 说明 |
|---|---|
| `ce_top8` | 原 CrossEncoder 前 8，再按预算筛选；作为配对基线 |
| `lexical_mmr` | 片段相关性与最大词面重复度的权衡，lambda 固定 0.7 |
| `paragraph_bundle` | 同段候选成组，以组内最高重排分数排序，能放下整组才选择 |
| `paragraph_bundle_mmr` | 同段候选成组后再做相同的去冗余选择 |

MMR 的相关性是每题 CrossEncoder logits 的 min-max 归一化；重复度是项目 Unicode tokenizer 产生的词项集合 Jaccard，不含标题。它是词面 MMR 基线，不代表语义向量 MMR 的全部效果。参考 [MMR 原论文](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf)。

同段成组只包含原候选池里已有的兄弟片段，不承诺整段已被召回。没有池外扩展、生成式压缩、隐式填入答案，也没有强制跨章节多样性。

每种方法最多 8 个原始片段，预算分别为 1,024 与 2,048 个旧基线所用的本地 MiniLM tokenizer 单位。来源 ID、标题、分隔符和重复原文均按同一个完整渲染函数计费，没有只对新方法免费合并重叠。不是 DeepSeek token 数。

参数、数据及实现指纹写入运行前创建的 `protocol.json`，没有根据本轮指标搜索 lambda 或选取最佳组合。所有题均评测，主段落指标分母 747，高亮指标分母 705，多段标注子组 144。

## 固定预算上限的实际结果

| 预算 | 方法 | 完整段落集合 / 747 | 完整高亮集合 / 705 | 多段标注集合 / 144 | 主指标平均实际用量 |
|---|---|---:|---:|---:|---:|
| 1,024 | 原重排前 8 | 389 | 464 | 22 | 953.8 |
| 1,024 | 词面 MMR | 392 | 468 | 21 | 987.3 |
| 1,024 | 同段成组 | 439 | 449 | 24 | 989.0 |
| 1,024 | 同段成组＋MMR | 440 | 448 | 22 | 988.4 |
| 2,048 | 原重排前 8 | 429 | 497 | 28 | 1,297.8 |
| 2,048 | 词面 MMR | 420 | 493 | 28 | 1,283.8 |
| 2,048 | 同段成组 | 477 | 490 | 30 | 1,290.7 |
| 2,048 | 同段成组＋MMR | 475 | 487 | 30 | 1,281.1 |

关键观察：2,048 上限下，同段成组的整段保留从 57.43% 提升至 63.86%，但高亮保留从 70.50% 降至 69.50%。不能把整段指标变化直接解释成关键证据或答案质量提高。1,024 上限下，该方法也出现段落指标上升、高亮指标下降。

本轮词面 MMR 在紧预算下的小幅变化，其按论文分组区间跨零；在较宽预算下没有优势。多段标注子组中，同段成组从 28 到 30 的变化也不足以证明稳定改善。所有方法的配对变化、实际用量与 2,000 次论文等权 bootstrap 均保留在报告中；区间没有做多重比较校正，仅用于探索。

同预算上限不等于实际用量一致，因此另设逐题实际用量控制：以 2,048 档原重排每题真正使用的额度作为该题新上限，重新运行全部预定方法。该控制不调参、不新增模型推理，基线选中片段必须精确复现。

在逐题用量控制下，原重排、词面 MMR、同段成组、成组加 MMR 的完整段落数分别是 429、422、471、471；完整高亮数分别是 497、494、483、482。成组的高亮下降依旧存在，不能据此宣称证据质量整体提升。每种方法实际用量不超过该题基线，但可以少用。

原重排基线先截取前 8 条再按预算筛选，而其他方法可以从更多候选补选。发现这个差异后追加了按重排分数从完整候选池依次补选的基线；这是事后对照，不是预注册实验。其结果和逐题记录见 `qasper-selection-packing-control-20261101-v2`，应结合该基线判断补选机制的影响。

在 1,024 预算下，补选基线完整段落数为 395、完整高亮数为 469，均高于原基线的 389 和 464；词面 MMR 分别为 392 和 468，未超过补选基线。同段成组分别为 439 和 449，仍表现为段落数上升、高亮数下降。2,048 预算及逐题实际用量控制下，补选基线与原基线的两项计数一致。因此不能把紧预算下相对旧基线的小幅变化直接归因于 MMR。

主实验和训练队列已核验 12,060 条选择记录的候选范围、token 计数与预算、汇总计数以及 9,221 条训练候选的来源和未标注状态；补选对照另核验 3,015 条记录的哈希、预算和汇总计数。这些检查不等同于人工判断证据是否相关。

## 训练集候选准备

完整训练集 888 篇论文、2,593 个问题已单独生成固定 BM25 候选。1,855 题满足当前可映射纯文本且可回答性不冲突的条件；其余 738 题保留排除原因，不强制变成训练样本。

每题最多导出 5 条排序靠前的未标注候选，总计 **9,221 条**。在全部可用训练候选中，排除了 **3,012 条**来自已知证据段落的记录，连同混合图表标注里可映射的文本证据和重复出现的证据段落一起排除。

每条候选明确保存：

- `status = unjudged_candidate_not_a_negative`
- `relevance = null`
- `review_status = pending`
- `training_use_allowed = false`

另存原始 QASPER 证据段落及替代标注集合供核对。这些记录**不是 9,221 条已核实负例**，不允许直接送入二元训练器。当前未运行教师判定或新增人工审阅，也没有训练模型。

训练队列入口只接受 `train`，核验训练／验证论文与问题 ID 不重叠；验证集只读取身份用于隔离检查，不使用验证案例构造队列，不读取测试集。

## 产物与复现

- 主集合选择：`artifacts/qasper-selection-dev-20261031-v1/`。目录沿用任务启动标签，协议内 UTC 时间对应本地 2026-11-01。
- 逐题实际用量控制：`artifacts/qasper-selection-cost-control-20261101-v1/`。
- 补选机制控制：`artifacts/qasper-selection-packing-control-20261101-v2/`。此前 v1 因任务中断不完整，保留供审计，不用于结论。
- 训练候选基线：`artifacts/qasper-diagnostic-train-20261101-v1/`。
- 待核实训练候选：`artifacts/qasper-training-review-20261101-v1/`，包含审阅队列、原证据和数据指纹。

```powershell
D:\conda\python.exe -m research_agent.learning.qasper_select `
  --bundle artifacts/qasper-diagnostic-dev-20261031-v2 `
  --dataset-dir data/datasets/qasper-v0.3 `
  --rerank-dir artifacts/qasper-rerank-dev-20261031-v1 `
  --output artifacts/新的集合选择目录 `
  --tokenizer-json models/multilingual-minilm-e8f8c211/tokenizer.json

D:\conda\python.exe -m research_agent.learning.qasper_selection_control `
  --bundle artifacts/qasper-diagnostic-dev-20261031-v2 `
  --dataset-dir data/datasets/qasper-v0.3 `
  --rerank-dir artifacts/qasper-rerank-dev-20261031-v1 `
  --selection-dir artifacts/已完成的集合选择目录 `
  --output artifacts/新的用量控制目录 `
  --tokenizer-json models/multilingual-minilm-e8f8c211/tokenizer.json

.\.venv\Scripts\python.exe -m research_agent.learning.qasper_training_queue `
  --bundle artifacts/qasper-diagnostic-train-20261101-v1 `
  --dataset-dir data/datasets/qasper-v0.3 `
  --output artifacts/新的训练审阅目录
```

训练候选基线使用 `qasper_diagnose --split train` 生成，其他参数保持诊断文档中的设置。所有输出必须为新目录，已有实验与数据不覆盖。

## 对后续工作的约束

不把同段成组或当前 MMR 自动设为默认升级。后续微调应在训练集核实支持关系，区分关键证据、背景、条件和真实无关内容；集合目标需要围绕问题所需的信息增量，不能只奖励凑齐原段落。上面两种证据粒度仍不能替代最终回答质量评测。
