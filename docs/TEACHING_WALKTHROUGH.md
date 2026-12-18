# 从零动手：检索排序与实验

> 历史资料。文中涉及的自动调研、定时任务或模型补检需要查阅当时的代码版本。

本流程使用虚构论文片段、问题、标签和手工构造的向量，演示真正的排序训练和评测代码。它不请求模型接口、不需要密钥；数据和向量分别标记为 `toy` 和 `test_fixture`，所有数字都只能用于理解流程，不能写成真实模型的提升结果。训练产物也不要配置到真实课题工作台。

在 Windows PowerShell 中进入项目根目录，确认已按 README 安装依赖。下面的目录名必须是尚未用过的新路径；重复运行时替换 `course-run-001`，程序拒绝覆盖已有输出。

## 1. 准备数据

```powershell
.\.venv\Scripts\python.exe -m scripts.create_teaching_corpus --output artifacts\course-run-001\dataset
```

打开 `dataset`：`corpus.jsonl` 是片段，`queries.jsonl` 是问题及来源分组与数据集划分，`qrels.jsonl` 是相关性判断，`vectors.json` 是构造的向量。样例总计 18 个片段、6 个问题，训练、验证、测试各 2 个问题。未知标签不应当冒充人工确认的不相关。

## 2. 训练联合排序器

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.train_joint --dataset artifacts\course-run-001\dataset --embedding-bundle artifacts\course-run-001\dataset\vectors.json --output artifacts\course-run-001\training --k 3
```

先由词面和向量召回、融合得到候选，再从已知相关与不相关的候选构造配对，训练线性排序模型；验证集选择参数，测试集用于最终查看。`training_report.json` 保存设置和结果，`features.jsonl` 是训练特征，`model.json` 是本次教学模型。这里训练的是小型线性重排器，不是训练大语言模型或 Embedding 模型。

## 3. 评测完整语料

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.evaluate_corpus --dataset artifacts\course-run-001\dataset --embedding-bundle artifacts\course-run-001\dataset\vectors.json --ranker artifacts\course-run-001\training\model.json --output artifacts\course-run-001\evaluation --split test --k 3
```

查看 `evaluation\evaluation_report.json` 中逐题的候选、排名、Recall@3、MRR@3、NDCG@3 和未标注数量。评测时未标注候选按零增益计算指标，这是不完整标注下的估计，并非人工认定它不相关。

## 4. 消融和配对对照

```powershell
.\.venv\Scripts\python.exe -m research_agent.learning.ablation --dataset artifacts\course-run-001\dataset --embedding-bundle artifacts\course-run-001\dataset\vectors.json --output artifacts\course-run-001\ablation --k 3
.\.venv\Scripts\python.exe -m research_agent.learning.compare_bootstrap artifacts\course-run-001\ablation\ablation_report.json --baseline full --candidate without_semantic --metric ndcg@3 --samples 100 --output artifacts\course-run-001\paired.json
```

三个模型分别重新训练：完整特征、去语义特征、去排名特征。它们使用同一批混合召回候选，并分别在验证集选参数，再冻结后比较测试集；去掉排序特征不代表从召回阶段移除了向量。配对比较先在来源组内平均，再按组重采样。此样例测试集只有两个来源组，区间只是计算方法演示，不能用来判断真实效果或统计显著性。`paired.json` 继承输入报告声明的数据及向量类型。

## 5. 对照 Agent 策略

Agent 的补检对照需要相同问题、固定课题语料、相同模型和预算，以及人工逐条事实判断；现有工具读取你准备好的运行记录，不自动运行或自动标注。先运行 [Agent 对照说明](AGENT_EVALUATION.md) 中的虚构样例，再按其中协议准备真实数据。记录调用次数与覆盖率，不能把预算上限当作实际调用，也不能把未知事实当成未覆盖。

## 可以讲清楚的核心问题

1. BM25 为什么能找词面匹配，语义向量为什么能召回不同表述，RRF 又如何融合两个排名？
2. 候选生成和重排序分别做什么？为什么固定候选池后，重排消融不能说明召回阶段的贡献？
3. 为什么来源分组后再划分训练、验证、测试，能降低同源题目泄漏的风险？验证集和测试集分别用于什么？
4. Recall、MRR、NDCG 分别关注什么？未标注候选会如何影响结果？少量来源组的 bootstrap 区间能说明什么？
5. Agent 什么情况下补检、为什么停止，怎样用人工事实覆盖与实际调用量比较策略？

真实研究需要另外收集并标注足量有代表性的论文和问题，独立冻结测试集，覆盖未判样本并记录实验协议；本示例不替代这些工作。
