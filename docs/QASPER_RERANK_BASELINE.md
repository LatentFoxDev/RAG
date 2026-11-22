# QASPER 固定候选重排基线

本轮推进第二个方向：用真实预训练 CrossEncoder 重排已有候选，保持第一项召回与第三项证据选择不变。它不训练模型，不启用线上重排，也不发起 DeepSeek 请求。

## 2026-10-31 实测结果

完整 1,005 题、37,325 个候选对已在本机 CPU 上完成推理。产物位于 `artifacts/qasper-rerank-dev-20261031-v1/`。

| 指标 | 原 BM25 顺序 | 预训练 CrossEncoder | 题目宏平均差 |
|---|---:|---:|---:|
| 完整标注段落集合保留（747 题） | 322 / 747，43.11% | 429 / 747，57.43% | +14.32 个百分点 |
| 最佳替代标注的段落覆盖率（747 题） | 48.97% | 64.25% | +15.27 个百分点 |
| 完整人工高亮集合保留（705 题） | 383 / 705，54.33% | 497 / 705，70.50% | +16.17 个百分点 |

段落指标：141 题改善、34 题退步、288 题两者完整、284 题两者不完整。句级指标：142 题改善、28 题退步、355 题两者完整、180 题两者不完整。句级分母较小，不能把两行数值的差异全部解释成切分问题。

主指标按 268 篇有合格问题的论文等权计算，提升 13.73 个百分点，2,000 次配对 bootstrap 的 95% 百分位区间为 [9.48, 18.07] 个百分点。它对应论文等权统计量，而不是表中的题目宏平均差。验证集结果支持重排方向继续研究，不证明独立测试或最终回答质量。

原候选中有完整标注集合的 646 题仍然是相同的候选可行范围；重排后有 217 题未保留完整集合，另有 101 题在候选阶段就缺证据。不能把全部剩余失败都交给重排解决。

平均证据串预算从约 1,296.1 增至 1,297.8 个本地 tokenizer 单位，提升没有伴随明显的平均上下文增大。实际完整推理和逐题计算约 806 秒，包含首次模型加载且期间运行了软件回归，只用于记录本次资源消耗。

退步案例核查发现一种必须区分的现象：某些问题的关键片段已经排第一，但同一标注段落尾部落到前 8 之外，严格整段指标仍判不完整。另一些问题确实遗漏了独立的实验条件或结果片段。不能仅凭分数把所有退步归为同一种错误，故保留两种粒度及待人工复核案例。

事后分组分析（用于定位下一步，不用于挑选本轮参数）：603 题至少有一套单段标注，完整集合保留为 306 → 401；144 题的每套合格标注都包含多个段落，保留仅为 16 → 28。其中 86 题的原候选存在最多 8 个片段可覆盖的集合，因此有 58 题在当前重排后仍遗漏部分标注；另 58 题在候选阶段即不完整。这个分组支持后续同时检查召回和集合选择，但多段标注不等于逻辑上必然需要多跳推理。

产物包含 `run_config.json`、1,005 份原始分数、`summary.json`、`highlights.json`、输入长度审计、39 个段落或高亮指标退步案例的并集与最终指纹核对。所有逐题分数、原始来源、实现指纹和重算结果已核对。案例状态为待审阅，来自验证集，明确不可作为训练数据。

新增重排测试 12 项、高亮证据测试 6 项；最终完整后端 501 项、前端 48 项、隔离浏览器 4 项通过；Ruff、Python 格式与含 TypeScript 检查的前端构建通过。原有约 514 kB 前端主包警告仍存在。

## 固定实验协议

- 输入：`artifacts/qasper-diagnostic-dev-20261031-v2/`，完整 QASPER v0.3 验证集 1,005 题，主段落指标资格保持为 747 题。
- 候选：复用前轮逐题 BM25 前 50 个正分片段（不足 50 时不补入其他片段），不使用已知标签向候选池补证据。全体共有 37,325 个问题—片段对。
- 重排器：`cross-encoder/ms-marco-MiniLM-L6-v2`，修订 `233902d25c440f23af6f7d6e94d2946bac0bee0a`。模型卡声明英文、MS MARCO 训练、Apache-2.0；这不能直接证明中文科研效果。
- 权重：约 90.9 MB safetensors，SHA-256 `821d1aa69520101d6e0737f78a042ae25b19e5cb9160701909d10434f4aeb0ae`，与仓库对应版本 LFS 元数据一致。
- 推理：复用线上已有 `rerank_local`，输入为问题与 `title + '\n' + text`，CPU、4 个 PyTorch 线程、batch 8、最大序列 512。使用 checkpoint 默认 Identity 激活，分数不是概率。
- 实测分词审计：37,325 对中没有超过 512 token，最长 418（含特殊 token）。该模型本轮没有输入截断；这不代表其他模型或数据也不会截断。
- 最终取前 8，再使用与前轮相同的本地 tokenizer 和 2,048 单位预算，不改变片段或来源。该预算不是 DeepSeek token 数。
- 运行环境：Intel i5-12500H、CPU PyTorch 2.10.0、Transformers 5.0.0、Sentence Transformers 5.2.2。运行期间同时做过软件回归，耗时不是隔离性能基准。

候选排名和原文经过指纹及逐条检查；模型只能接收问题、片段身份和原文，不接收正确答案、证据标签或 oracle。推理结束后才使用标注计算指标。

## 两层证据指标

主指标沿用前轮的完整标注段落集合保留，同时报告已知段落覆盖率、改善／退步数量和上下文开销。不同人工标注是替代集合，保留任一完整集合即可。

次要指标映射原始 `highlighted_evidence`，检查人工高亮句子的完整保留。只进行空白规范化、保留 Unicode 字符位置，允许多个片段共同覆盖一句话；匹配不到的证据不能删掉后算成功。次要指标只纳入至少有一套完整可映射高亮标注的主评测题，分母可能不同。

两者都不是回答正确率，也不把未标注片段自动视为错误。句级结果是对原始标注粒度的敏感性检查，不用来选择当前模型或重新调整本轮参数。

统计同时报告题目宏平均与按论文等权的配对 bootstrap（2,000 次、seed 42、百分位区间）。两种统计量的分母和权重不同，不能将论文等权区间直接附到题目宏平均差上。

## 复现

本机模型已保存在 `models/ms-marco-MiniLM-L6-v2-233902d2/`，带 `download_manifest.json`，每次评测会重新检查本地文件校验值。模型和数据均不提交到代码仓库。

其他机器可用 Hugging Face `snapshot_download` 下载上述**固定修订**的 `README.md`、`config.json`、`model.safetensors`、`special_tokens_map.json`、`tokenizer.json`、`tokenizer_config.json`、`vocab.txt`。准备 `download_manifest.json`，字段包含 `repo_id`、`revision`、`license`、各文件的 `files_sha256`；权重应与上面公布的固定校验值相同。评测入口不自动下载。

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:TOKENIZERS_PARALLELISM='false'
D:\conda\python.exe -m research_agent.learning.qasper_rerank `
  --bundle artifacts/qasper-diagnostic-dev-20261031-v2 `
  --dataset-dir data/datasets/qasper-v0.3 `
  --output artifacts/新的重排实验目录 `
  --tokenizer-json models/multilingual-minilm-e8f8c211/tokenizer.json `
  --model-path models/ms-marco-MiniLM-L6-v2-233902d2 `
  --threads 4
```

中断后可对同一输出目录加 `--resume`；输入、代码、模型身份和运行参数必须一致。逐题分数原子保存，已完成实验拒绝覆盖。结果位于 `summary.json`，逐题原始分数位于 `scores/`。

```powershell
D:\conda\python.exe -m research_agent.learning.qasper_highlights `
  --bundle artifacts/qasper-diagnostic-dev-20261031-v2 `
  --dataset-dir data/datasets/qasper-v0.3 `
  --rerank-dir artifacts/已完成的重排实验目录 `
  --output artifacts/已完成的重排实验目录/highlights.json
```

句级审计复用已保存结果，不调用任何模型，输出文件也必须尚不存在。

## 解释边界

- 这是验证集开发实验，不是独立最终测试，更不是通用科研问答准确率。
- 预训练模型与领域微调是不同阶段；本轮尚未用 QASPER 训练。
- 固定候选意味着重排无法补回召回阶段没有找到的证据。
- 逐段评分不直接优化多段证据共同支持问题的能力；后续集合选择应继续保持相同候选，独立比较。
- 模型加载报告只有旧 checkpoint 的 `bert.embeddings.position_ids` 额外项提示；没有报告缺少训练权重。这是固定位置编号缓冲区兼容提示，不是测试指标。
- 本地英文模型没有被自动配置到主要服务；项目线上行为保持原配置。

参考：[模型卡](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)、[官方 CrossEncoder 使用说明](https://www.sbert.net/docs/cross_encoder/usage/usage.html)。
