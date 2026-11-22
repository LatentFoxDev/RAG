# 上下文检索退步诊断与向量融合

## 逐题高亮证据检查

本分析复用已完成并校验的 QASPER 验证集排名，不重新训练模型。只包括有合格人工高亮映射的 **705 题**；一题可能有多套替代标注，完成任一套视为完整保留。已知高亮之外的片段仍可能有用，不能当作负例。

比较同一 ModernBERT 下的独立片段编码与 Late Chunking，统计前 8 条：

| 分类 | 题数 | 涉及论文数 |
|---|---:|---:|
| 独立编码完整、Late Chunking 不完整 | 138 | 106 |
| 独立编码不完整、Late Chunking 完整 | 41 | 38 |
| 两者都完整 | 353 | 206 |
| 两者都不完整 | 173 | 119 |

138 道退步题中，Late Chunking 的前 50 条都能覆盖一套标注高亮；其中 **103 题**第一次完整覆盖出现在第 9～16 条、34 题在第 17～32 条、1 题在第 33～50 条。这里是“首次完整覆盖所需的前 K 个片段”，不是某个单一片段的相关性排名。未被前 50 覆盖不等于证据不在全文。

退步组前 8 条来自的不同段落数：独立编码平均约 7.55，Late Chunking 平均约 7.54；不能把退步简单归因于同一段落的重复片段。不同段落仍可能语义相似，这个计数不能检验它们是否重复或无关。

一个具体案例：论文 `1503.00841` 的问题是“使用了什么背景知识”。其中一套标注高亮指出方法使用带标签的特征作为先验知识；包含该高亮的片段 `1503.00841:s1:p0:c0` 在独立编码中排第 6，在 Late Chunking 中排第 10。Late Chunking 前几条也讨论先验知识，但其未标注状态不能证明没有回答价值。该案例说明一种排序变化，不能代表全部问题，也不证明变化原因。

事后候选深度敏感性分析（完整高亮集合 / 705）：

| 方法 | 前 8 | 前 16 | 前 32 | 前 50 |
|---|---:|---:|---:|---:|
| 独立编码 | 491 | 601 | 664 | 693 |
| Late Chunking | 394 | 555 | 661 | 699 |
| BM25 + 独立编码 RRF | 471 | 572 | 659 | 694 |
| BM25 + Late Chunking RRF | 433 | 554 | 655 | 699 |

前 16 比前 8 包含更多候选，覆盖上升是候选集合扩大的描述，不代表应把全部 16 条送给大模型，也不是重排或最终回答质量。不同候选数量的排序、上下文预算和成本需要单独比较。

产物：`artifacts/qasper-context-failure-analysis-20261101-v1/` 保存可定位原文的逐题记录；`artifacts/qasper-context-k-sensitivity-20261101-v1/` 保存候选深度分析。案例由原标注自动映射，未标记为人工复审。

## 候选改进：训练集选择向量融合权重

按独立编码向量 A 和上下文向量 B 构造 `normalize(alpha*A + (1-alpha)*B)`；alpha 为 1 表示独立编码，0 表示 Late Chunking。比较 0、0.25、0.5、0.75、1 五档。使用原模型、原片段、512 token 窗口，问题与文档的编码和任务前缀保持原实验协议。

按固定哈希种子从 QASPER 训练集抽取 80 篇论文，以其中合格问题的完整高亮 @8 选单一全局权重，分数相同时选择 alpha 更大的方案。训练和验证论文 ID 强制不重叠。模型权重不训练；这是超参数选择，不是神经网络微调。alpha=0.5 作为额外固定对照保留，不能在看过验证结果后冒充训练选中权重。验证集已有前期探索历史，因此即使选参来自训练集，验证结果依然是开发阶段探索，不是独立最终测试。

### 实际训练集选参与验证结果

固定抽取的 80 篇有 259 个问题，其中 165 个符合高亮主指标条件。alpha 从 0 到 1 的五档在高亮 @8 下分别为 **84、100、108、106、105 / 165**，按预设规则选中 **0.5**。这是样本上的 3 题差距，不能单凭它证明该权重普遍最优。

冻结权重后在完整验证集对照，端点 0 和 1 对每题的前 50 排名必须分别精确复现旧实验：

| 方法 | 完整段落 @8 / 747 | 完整段落 @50 / 747 | 完整高亮 @8 / 705 | 完整高亮 @50 / 705 |
|---|---:|---:|---:|---:|
| 独立编码（alpha=1） | 426 | 716 | 491 | 693 |
| Late Chunking（alpha=0） | 350 | 732 | 394 | 699 |
| 向量融合（alpha=0.5） | 420 | 728 | 471 | 698 |

与独立编码相比，融合的完整段落 @8 有 39 题改善、45 题退步；高亮 @8 有 30 题改善、50 题退步；段落 @50 有 13 题改善、1 题退步。这说明融合在当前设置下保留了一部分前 50 的覆盖收益，但没有在前 8 的两个指标上超过独立编码。

论文等权配对 bootstrap（2,000 次）的高亮 @8 差值为约 **-2.21 个百分点**，95% 百分位区间约 **[-5.53, 1.11]** 个百分点；区间包含零。段落 @8 的论文等权差值约 **+0.21 个百分点**，区间约 **[-2.99, 3.31]**，同样包含零。论文等权统计量和上表题目计数的差值不同；这是多个探索性比较中的结果，区间没有多重比较校正，不代表独立测试中的可靠提升或退步。

BM25 融合后，独立编码的段落 @8/@50 为 404/714、高亮 @8/@50 为 471/694；向量融合后分别为 398/722 和 462/697，也没有出现前 8 的一致改善。本实验没有用重排器处理这些候选，也没有生成回答；前 50 的覆盖差异能否转化成最终效果还需要直接验证。

融合验证全量 GPU 推理约 606 秒，参数和输入指纹、训练选参、逐题排名和指标分别保存。训练集早期运行曾遇到一篇没有正文片段的论文：程序已改为空候选并保留排除状态；失败目录保留，不用于统计。训练集／验证集的身份隔离、权重重算、RRF、证据覆盖及两端排名均已由独立审计程序检查。另对固定 5 篇、20 题重新执行真实 GPU 推理，显式构造归一化混合向量后得到的排名与已保存结果一致；这是计算核验，不是独立效果测试。

产物：`artifacts/qasper-vector-fusion-train-20261101-v2/`、`artifacts/qasper-vector-fusion-dev-20261101-v1/`、`artifacts/qasper-vector-fusion-audit-20261101-v1/`、`artifacts/qasper-vector-fusion-probe-20261101-v1/`。代码为 `research_agent/learning/qasper_context_vector_fusion.py`；复核与数值检查入口分别为 `qasper_vector_fusion_audit.py`、`qasper_vector_fusion_probe.py`。

当前处理：继续保留独立编码为对照，向量融合仅保留离线研究实现；暂不启用为线上默认。后续可以对选出的退步样本逐条核验支持关系，并用相同重排器检验前 50 的召回差异是否能改善前 8 和回答，再决定是否投入同论文难例训练。

## 前 50 的收益经过重排后还剩多少？

上面结果出来后追加此开发集对照：各方法保留自己的前 50 候选，对候选并集中的每个问题—片段对只运行一次相同的预训练 CrossEncoder，再按该共享分数分别在各候选池内排序。重排器输入为问题和 `标题 + 换行 + 片段`；没有为任何方法补入人工标注证据。相同片段无论来自哪个候选池，使用同一个分数。

使用 RTX 3050 计算 1,005 题的 47,526 个不重复问题—片段对；最长 456 token，**没有超过该重排器的 512 token 上限**。对同一批 37,325 个 BM25 问题—片段对，GPU 与上一轮 CPU 分数最大绝对差约 0.0000203，所有问题的 BM25 重排前 8 顺序一致。逐题输入、分数、来源、证据覆盖和汇总已重算；运行时间约 198 秒，不包含模型下载，也不是不同硬件的正式性能基准。

| 候选池 → 共同 CrossEncoder 重排 | 前 8 完整段落 / 747 | 前 8 完整高亮 / 705 |
|---|---:|---:|
| BM25 | 429 | 497 |
| 独立编码（alpha=1） | 434 | 500 |
| 向量融合（alpha=0.5） | 436 | 503 |
| Late Chunking（alpha=0） | 437 | 504 |
| BM25 + 独立编码 RRF | 436 | 502 |
| BM25 + 向量融合 RRF | 436 | 502 |

在固定的 2,048 个本地 MiniLM tokenizer 单位预算下，前 8 经过完整片段装入后的以上计数均未变化；这不是 DeepSeek token 预算。

纯向量候选中，相比独立编码，向量融合在重排后段落指标 **2 题改善、0 题退步**，高亮指标 **3 题改善、0 题退步**。论文等权配对 bootstrap 的高亮差值约 +0.30 个百分点，95% 百分位区间约 [0, 0.69] 个百分点；区间包含零，且这是观察开发集后追加的多项探索，不能视为可靠的独立提升。BM25 混合候选中，融合与独立编码的段落及高亮计数均相同。

因此，在本次具体任务和模型设置下，融合的部分前 50 覆盖差异经过重排后只对应很小的前 8 差异；**尚无充分证据证明它能提升最终回答**。下一步应使用未参与开发决策的评测材料、真实上下文预算及回答支持性核验，而不是仅凭多出的 2～3 题宣称模型有效。

对这 3 道“融合后高亮完整覆盖由失败变成功”的开发集题目做原文复核，进一步发现指标本身的局限：

- `1809.06537` 的问题要求评价指标，融合新增的 `s12:p0:c0` 包含精确率、召回率、F1 和准确率的标注句，属于指标对应的明确改善。
- `1910.08293` 的问题要求模型与基线的差距，新增 `s25:p0:c0` 主要指向结果表；标注高亮被完整找到，并不等于纯文本上下文包含计算差距所需的表格数值。
- `2003.03014` 的标注高亮跨相邻片段；独立编码虽未完整覆盖整段高亮，已返回的后续片段包含与问题相关的用词信息。严格覆盖失败不等于系统必然答错。

这是针对三个已知差异案例的助手复核，非独立人工标注，也不能推广为整体比例。它说明单看完整高亮指标可能高估或低估真正的回答支持度，因此还需直接检查答案与引文。

结果和逐题输入位于 `artifacts/qasper-fusion-rerank-dev-20261101-v1/`；独立重算位于 `artifacts/qasper-fusion-rerank-audit-20261101-v1/`，CPU/GPU 一致性记录位于 `artifacts/qasper-cpu-gpu-score-check-20261101-v1/`。可复现代码分别为 `research_agent/learning/qasper_fusion_rerank.py`、`qasper_fusion_rerank_audit.py` 和 `qasper_cpu_gpu_score_check.py`。

## 复现命令

在项目根目录使用已配置的 GPU 环境；`新...` 均为尚不存在的目录，不能覆盖上一次实验。先生成训练集选参结果，再把该目录传给验证集；运行读取本地模型，不调用 DeepSeek。

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_DISABLE_PROGRESS_BARS='1'
.venv-rag-gpu\Scripts\python.exe -m research_agent.learning.qasper_context_vector_fusion `
  --bundle artifacts/qasper-diagnostic-train-20261101-v1 `
  --dataset-dir data/datasets/qasper-v0.3 `
  --model-path models/modernbert-embed-base-d556a88e `
  --source-experiment artifacts/qasper-context-dev-20261101-v1 `
  --output artifacts/新训练选参目录

.venv-rag-gpu\Scripts\python.exe -m research_agent.learning.qasper_context_vector_fusion `
  --bundle artifacts/qasper-diagnostic-dev-20261031-v2 `
  --dataset-dir data/datasets/qasper-v0.3 `
  --model-path models/modernbert-embed-base-d556a88e `
  --source-experiment artifacts/qasper-context-dev-20261101-v1 `
  --train-selection artifacts/新训练选参目录 --output artifacts/新验证对照目录

.venv-rag-gpu\Scripts\python.exe -m research_agent.learning.qasper_vector_fusion_audit `
  --train-bundle artifacts/qasper-diagnostic-train-20261101-v1 `
  --dev-bundle artifacts/qasper-diagnostic-dev-20261031-v2 `
  --dataset-dir data/datasets/qasper-v0.3 --train artifacts/新训练选参目录 `
  --dev artifacts/新验证对照目录 --baseline artifacts/qasper-context-dev-20261101-v1 `
  --output artifacts/新融合核验目录

.venv-rag-gpu\Scripts\python.exe -m research_agent.learning.qasper_fusion_rerank `
  --bundle artifacts/qasper-diagnostic-dev-20261031-v2 `
  --dataset-dir data/datasets/qasper-v0.3 --fusion artifacts/新验证对照目录 `
  --fusion-audit artifacts/新融合核验目录 --model-path models/ms-marco-MiniLM-L6-v2-233902d2 `
  --tokenizer-path models/multilingual-minilm-e8f8c211/tokenizer.json `
  --output artifacts/新重排对照目录 --batch 16
```

以上实验对已有逐论文或逐问题结果支持身份校验后续跑；模型、参数或实现变化需要新目录。完整训练集先前的 `qasper-vector-fusion-train-20261101-v1` 因空正文中断，未用于选参。
