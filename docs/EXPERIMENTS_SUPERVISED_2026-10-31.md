# 真实标注排序训练与消融：探索记录

## 做了什么

**后续敏感性检查的重要发现：**在保持原排名和相同 8 个测试问题不变时，恢复此前被屏蔽且与 NIST 最终判断一致的标签，RRF 的 NDCG@10 从 0.2756 变为 0.4296，线性排序器从 0.3833 变为 0.3984，两者的观察排序反转。因此原标签下的结果不能单独用作模型提升结论。详细口径见下方“标签屏蔽敏感性分析”。

本次训练一个 13 维成对线性排序器：先用 BM25 与本机 MiniLM 向量生成固定混合候选，再根据人工判断在候选中构建不同相关等级之间的偏好对。训练集拟合，验证集按 NDCG@10、MRR@10、较小 C 选参，冻结后在测试集评估；主模型和向量模型均未微调。随后在相同混合候选上独立重训完整特征、去语义特征、去排名特征三组。

融合使用 RRF：各路排名为 `r` 的候选贡献 `1/(60+r)`，同一候选的各路贡献相加。排序器把候选表示成词面匹配、语义相似度、各路排名等 13 维特征 `x`，计算 `w·x`。对同一问题下相关程度较高的 `x+` 和较低的 `x-`，训练目标鼓励 `w·(x+−x-)` 为正；实现采用带 L2 正则的成对逻辑回归，并给每个问题的偏好对做权重归一化。只有**实际进入重排候选且有明确不同标签**的片段才构成训练对，未知项不被造为负例。

数据来自 [BEIR TREC-COVID](https://huggingface.co/datasets/BeIR/trec-covid)，相关性等级与 [NIST TREC-COVID](https://ir.nist.gov/trec-covid/qrels5.html) 核验。判断对应的是**论文文档**；本实验的输入仅是标题和摘要，不是段落证据标注。抽样得到 3000 篇摘要、50 个主题，训练/验证/测试为 30/10/10 个主题。未标注不当作训练负例；0 是来源数据中的人工不相关，1 和 2 是不同程度的相关。

数据有重要限制。为了满足当前的来源分组检查，抽样内的 677 条原有判断因分区不一致被屏蔽；之后又排除 31 条 NIST 最终版不存在、1 条等级不一致的判断，保留 615 条与 NIST 一致的判断。被屏蔽的判断并非真正未知，而当前评测会把它们按未知处理，因此正例分母和零增益估计都会有偏差。原始数据中 50 个主题按共享已知正例连接后形成一个 46 题的大组，主题及文献相关性很强；分区后的组也不能视为严格统计独立。训练集有已知正例的问题组成两个来源组，不能当作 29 个独立来源组。

这不是官方完整语料的 TREC-COVID 分数、段落证据正确率或中文质量测量。完整检索语料同时包含测试文献，因此也不是未见文献的归纳泛化测试。数据来源、哈希、许可、原始判断和转换规则见[数据说明](../artifacts/trec-covid-supervised-20261031/README.md)；底层论文许可并不一致，不能直接将语料打包商用。

## 主对照

训练时 30 个问题中有 23 个在实际混合重排候选内形成至少一个偏好对，共 192 对；验证集只有 5 个问题有已知正例，C 从 0.1、1、10 中选中 10。测试 10 个问题中 8 个有已知正例并进入下表宏平均；其余 2 个没有已知正例，不作为零分题。

| 方法 | 已知标签 NDCG@10 | MRR@10 | Recall@10 | 前 10 未标注数 |
|---|---:|---:|---:|---:|
| BM25 | 0.2673 | 0.2188 | 0.3958 | 89/100 |
| 本地向量 | 0.2610 | 0.2917 | 0.3542 | 90/100 |
| RRF 融合 | 0.2756 | 0.2188 | 0.4583 | 88/100 |
| RRF + 训练排序器 | 0.3833 | 0.3056 | 0.6250 | 86/100 |

这是一次小样本观察，不足以证明总体提升。排序指标仅对 8 个有已知正例的问题取宏平均，未标注数量则统计全部 10 个测试问题的前十结果，两者分母不同。MRR/NDCG 对未知暂按零增益计算；Recall 分母仅含当前保留的已知正例。独立重跑评测得到相同逐指标数值，证实本次离线流程一致，不等于独立数据验证。原始结果见 `artifacts/trec-nist-verified-ranking-20261031/training/training_report.json` 和 `evaluation/evaluation_report.json`。

## 固定候选消融

| 重排模型 | NDCG@10 | MRR@10 | Recall@10 |
|---|---:|---:|---:|
| 完整 13 维 | 0.3833 | 0.3056 | 0.6250 |
| 去语义特征 | 0.3252 | 0.3500 | 0.4167 |
| 去排名特征 | 0.3964 | 0.3420 | 0.6458 |

每组都独立训练、在验证集选参，三个模型使用同一混合召回候选；去语义重排特征并不等于关闭向量召回。不同指标方向不一致、测试只有 8 个有正例的问题，不能下结论说哪一组稳定更优。配对组重采样结果保留在实验目录，但由于原主题高度关联、判断被屏蔽，这些区间不满足清晰的独立来源假设，不作为确认性统计推断。

新增的候选上界诊断在**已知测试标签**下，将候选里的已知正例排到理论最前：8 个计分问题中，2 个的已知正例未全部进入重排候选；已知标签理想 NDCG@10 的问题宏平均为 0.75。它可以辅助区分候选池限制和排序空间，但该理想排序直接使用测试标签，不能部署，未知候选也仍可能相关。详见 `candidate-oracle.json` 及 `TRAINING_CORPUS.md`。

## 标签屏蔽敏感性分析

后续没有修改训练数据、模型或排名，仅对同一 3000 篇摘要和冻结的前十排名，恢复此前因跨来源分区被屏蔽、且 BEIR 与 NIST 最终版等级一致的测试判断。为避免问题数量变化影响比较，下表仍只看原有的相同 8 个计分问题：

| 方法 | 原标签 NDCG@10 | 恢复后 NDCG@10 |
|---|---:|---:|
| BM25 | 0.2673 | 0.4070 |
| 向量 | 0.2610 | 0.3926 |
| RRF | 0.2756 | 0.4296 |
| RRF + 线性排序器 | 0.3833 | 0.3984 |

线性排序器的 Recall@10 从 0.6250 变为 0.4124，是因为恢复判断后已知相关文献的分母变大；排序本身没有变化。若对恢复后全部 10 题计算，题目集合也变了，不能与原 8 题的均值直接比较。恢复判断会重新引入跨来源关联，且未知仍然很多；这是观察过测试结果后的事后敏感性分析，不是独立测试，也不能证明 RRF 总体更优。逐题数据、输入指纹和复现命令见[标签屏蔽敏感性实验](../artifacts/trec-label-sensitivity-20261031/README.md)。

## SciFact 外部数据探索

将上述已经训练和选参的排序器直接用于 [SciFact](https://github.com/allenai/scifact) 开发集：5183 个摘要、188 个有人工证据的科研主张，共 209 个已知正例。支持与反驳同样是检索相关，均作为正例；112 个没有人工证据的主张被排除，不当作负例。这里是用主张检索证据文献，与自然语言提问以及完整论文段落检索不同，且官方测试集没有公开标签。

| 方法 | 已知标签 NDCG@10 | MRR@10 | Recall@10 | 前 10 未标注数 |
|---|---:|---:|---:|---:|
| BM25 | 0.8176 | 0.7884 | 0.9242 | 1693/1880 |
| 本地向量 | 0.6222 | 0.5918 | 0.7500 | 1726/1880 |
| RRF 融合 | 0.7393 | 0.7034 | 0.8783 | 1701/1880 |
| TREC 训练排序器 | 0.8037 | 0.7728 | 0.9208 | 1694/1880 |

本次 TREC 排序器在 SciFact 上高于 RRF 但低于 BM25，不能把单个方法描述为两个数据集上都最优。按 164 个已知证据关联组配对重采样，来源组宏平均 NDCG 的差为：排序器减 RRF +0.0541，区间 [0.0179, 0.0925]；排序器减 BM25 -0.0090，区间 [-0.0410, 0.0222]。这只是探索性分析，未标注绝大多数、数据选择和分组依赖会影响区间解释，不能单凭区间声称泛化或因果改善。与 TREC 抽样语料的标题和摘要完全一致项为零，但未检查近重复和 DOI，不能证明两者完全独立；两个数据都涉及生物医学。数据、许可和排除规则详见 [SciFact 数据说明](../artifacts/scifact-external-20261031/README.md)，逐题结果及重采样记录在 `scifact-external/` 和 `scifact-paired-*.json`。

## 真实接口稳定性

真实 DeepSeek 诊断中，一次分析输出触及 6000 token 上限，其中服务报告 5362 为推理 token，另一次重试 6000 均为推理 token；不能简单归因于原文引用太长。项目现在在截断后提供预算内的精简重试，并支持仅针对官方 DeepSeek 接口显式控制思考模式；默认保持服务商原行为。单次关闭思考的复测完成，但不能据此推断准确率或整体稳定性，配置方法、失败与成本边界见 [Agent 可靠性记录](AGENT_RELIABILITY.md)。

实验设计审阅使用了 Scientific Critical Thinking skill；参考：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)。

## 复现与验证

所用数据、来源文件与转换记录在上述两个数据目录；训练参数及指纹在 `artifacts/trec-nist-verified-ranking-20261031/protocol.json`，SciFact 配置在 `external-protocol.json`。实验用固定本地 MiniLM 权重及独立端口 `18921`，实验结束后已停止服务。示例按项目根目录执行，并为每次实验指定**从未存在过的新输出目录**：

```powershell
# 单独终端启动本机 CPU 向量服务，结束后 Ctrl+C。
D:\conda\python.exe -m research_agent.local_embeddings --model-dir models\multilingual-minilm-e8f8c211 --port 18921 --threads 4

# 原实验已留下经身份校验的本地缓存；该目录包含文本向量，应保护其内容。
.\.venv\Scripts\python.exe -m research_agent.learning.train_joint --dataset artifacts\trec-covid-supervised-20261031\dataset-nist-verified --output artifacts\ranking-reproduce-001 --embedding-url http://127.0.0.1:18921/v1 --embedding-model paraphrase-multilingual-MiniLM-L12-v2@e8f8c211 --cache-dir artifacts\trec-ranking-experiment-20261031\training\embedding_cache --k 10
.\.venv\Scripts\python.exe -m research_agent.learning.ablation --dataset artifacts\trec-covid-supervised-20261031\dataset-nist-verified --output artifacts\ablation-reproduce-001 --embedding-url http://127.0.0.1:18921/v1 --embedding-model paraphrase-multilingual-MiniLM-L12-v2@e8f8c211 --cache-dir artifacts\trec-ranking-experiment-20261031\training\embedding_cache --k 10
.\.venv\Scripts\python.exe -m research_agent.learning.candidate_oracle --dataset artifacts\trec-covid-supervised-20261031\dataset-nist-verified --report artifacts\ablation-reproduce-001\ablation_report.json --output artifacts\oracle-reproduce-001.json
.\.venv\Scripts\python.exe -m research_agent.learning.evaluate_corpus --dataset artifacts\scifact-external-20261031\dataset --output artifacts\scifact-reproduce-001 --embedding-url http://127.0.0.1:18921/v1 --embedding-model paraphrase-multilingual-MiniLM-L12-v2@e8f8c211 --cache-dir artifacts\trec-ranking-experiment-20261031\training\embedding_cache --ranker artifacts\ranking-reproduce-001\model.json --split test --k 10
```

本实验权重与向量地址和模型绑定，没有自动启用到工作台。不同机器、模型或依赖可能产生细微差异；权重、标签及语料均应重新核验再用于其他场景。项目全量验证：后端 424 项测试、前端 36 项单元测试和 4 项浏览器测试通过，Ruff、类型检查、构建及格式检查通过；前端主包超过 500 kB 的构建提示仍存在。
