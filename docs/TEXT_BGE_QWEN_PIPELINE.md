# 统一检索：文字 BGE 与原始 Qwen 两级重排

> 历史实验记录。当前工作台使用 BM25 和语义向量融合文字候选，并将其与视觉候选融合后交给 Qwen 图文重排。当前配置见[使用手册](USER_GUIDE.md)和[多模态重排说明](MULTIMODAL_RERANKER.md)。

> 2026-11-04：本机已切换为原始 Qwen3-VL-Reranker-2B 的 NF4 加载，并允许在远程文字 BGE 失败时明确告警后保留文字召回排序。本文后续关于 8B 的配置和实测为此前记录；2B 的当前配置、验证范围和 8B 量化副本见[多模态重排说明](MULTIMODAL_RERANKER.md)。

## 一次检索如何运行

```text
用户提问
  ├─ Chunk BM25 + Chunk 语义向量 → 按 Chunk ID 做 RRF → 最多 100 个 Chunk 候选
  │                              ↓
  │              QASPER 微调 BGE CrossEncoder 文字重排
  └─ ColSmol 检索 PDF 页面；附图时还可用 SigLIP 检索页面
                                 ↓
              将文字候选按来源与页码映射到 PDF 页面
                    同页合并，各路排名 RRF 融合
                                 ↓
       主模型已配置时可判断证据缺口并补检；每轮复用上述步骤
                                 ↓
      原始 Qwen3-VL-Reranker-8B 对融合候选进行图文重排
                                 ↓
                       返回原文或可查看的原页
```

这是单次自动检索流程，不需要用户选择检索渠道。文字 BGE 只处理问题和文字候选，不能给纯视觉页面直接打分；图文合并后的 Qwen 能处理页面图片与文字，也能对没有页面图片的文字候选打分。相同 PDF 页才合并，不同页面保留为不同候选。两种模型的分数不直接相加；融合使用排名，Qwen 分数用于最终候选排序，均不是正确率。

文字初排使用 QASPER 随机负例微调的 `BAAI/bge-reranker-v2-m3` 权重；多模态阶段使用**原始** Qwen3-VL-Reranker-8B，未加载本项目的 LoRA。QASPER 微调主要基于英文论文，不能据此保证中文科研问题的表现。BGE 重排最多 100 条文字候选，Qwen 默认重排融合后的最多 20 条候选。只传图片时没有文字候选，不会伪称执行了 BGE。

检索响应的 `trace.text_rerank` 记录各轮文字模型是否执行、候选数和模型；`trace.multimodal_rerank` 记录 Qwen 候选数与其中包含页面图片的数量。界面同样显示文字和多模态两个阶段。文字服务在首轮不可用时会明确报错；补检中断时保留已完成的轮次并标记未完成。Qwen 失败时会提示并保留融合排序。模型异常、候选为空或功能未配置时不会标记为成功。

## 重要范围

- 这是“智能检索”入口。现有“循证问答”仍单独重新走文字检索；配置 BGE 后该文字路径也能使用 BGE，但**尚未复用本次 Qwen 图文候选**。
- 目前返回 PDF 原页及文字定位，不会自动读取图表数值或把图片交给回答模型生成视觉答案；扫描页需要 OCR 才能参加文字引用。
- 多轮补检是对证据缺口再次检索，不等同于已完成的多跳问答。
- 目前缺少真实中文科研 PDF 的独立评测，也未证明两级重排整体优于单一重排或额外延迟值得；离线 QASPER 的 BGE 结果不能直接作为组合流程的收益。

## 服务器与本机配置

文字模型可通过本机 SSH 隧道访问，配置项如下；令牌只写入本机受保护的环境配置，不放在前端或命令行参数中。远程地址必须是 `127.0.0.1` 或 `localhost`。

```dotenv
RESEARCH_CROSS_ENCODER_URL=http://127.0.0.1:18895
RESEARCH_CROSS_ENCODER_TOKEN=填写文字重排服务令牌
```

如果同时配置 URL 和 `RESEARCH_CROSS_ENCODER_PATH`，优先远程服务。未配置 URL 时仍可通过 `RESEARCH_CROSS_ENCODER_PATH` 使用本地模型；主文字混合检索有候选时需要配置其中一项。统一检索默认在重排不可用时返回错误。显式启用 `RESEARCH_CROSS_ENCODER_ALLOW_FALLBACK` 后才会返回带告警的召回结果。远程服务令牌可与已部署的本机 Qwen 隧道令牌相同，但仍应单独显式配置。

这次服务器代码位于 `/aiarena/gpfs/ResearchAgent-text-reranker-20261102-v2/project`；它使用原先 QASPER 随机负例模型目录 `/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1/qasper-domain-runs-v1/train-random/model`。服务器先设置 `RESEARCH_RERANK_SERVICE_TOKEN`，然后用安装好 PyTorch、Transformers 和 Sentence Transformers 的环境运行：

```bash
python -m research_agent.text_reranker_service \
  --model-dir <文字模型目录> --model-name 'BGE-reranker-v2-m3 QASPER finetuned' \
  --device cuda:1 --port 18895
```

服务只监听服务器 `127.0.0.1`。本机通过已有的通用隧道脚本连接；参数使用当前任务节点，节点变更时须相应调整：

```powershell
.\scripts\connect_remote_reranker.ps1 -ServerName <节点地址> -SshPort <SSH端口> -LocalPort 18895 -RemotePort 18895
```

原有 Qwen 隧道使用另一端口，应保持可用。节点任务结束、隧道断开或服务器重启后需要重新启动服务及隧道，不能把调试节点视为永久托管。

## 实测与复现

已用 9 对固定的 QASPER 问题—片段核对真实 BGE 服务原始分数，和上次实验记录的最大绝对差为约 `0.0000049`。可运行：

```powershell
.\.venv\Scripts\python.exe scripts\smoke_remote_bge_qasper.py --url http://127.0.0.1:18895 --token-file <本机令牌文件>
```

另在隔离临时课题导入一份已有真实英文 PDF，不调用主语言模型：文字 BGE 重排 94 个候选，ColSmol 页面检索执行，原始 Qwen 重排 18 个含页面图片的候选并成功返回。该次包含首次加载和建索引，约 60 秒，是功能联调，**不是**效果或速度基准。真实资料上的证据质量、回答质量和延迟仍需另行评测。

配置当前工作台后，又在原有演示课题发送一条真实文字检索请求：BGE 处理 100 个文字候选、原始 Qwen 处理 20 个融合候选；由于该演示课题没有已保存 PDF 原页，Qwen 本次的页面图片数为 0。DeepSeek 共调用 5 次，报告 31,238 tokens，复核后仍未确认所有要点；总耗时约 89 秒，其中 Qwen 评分约 3.6 秒。该单次记录不是时延基准，亦不证明结果充分或回答正确。

本次回归中后端 `pytest` 707 项通过、`ruff check .` 通过；前端类型检查、构建及 53 项单元测试通过；浏览器端 5 项通过、3 项可选 GPU／多轮环境测试跳过。隔离真实 PDF 联调和浏览器端测试分别覆盖不同层次，不能相互替代，也不能证明多模态回答质量。

过去的文字、图文对照和适用边界见[重排实验](QASPER_SPIQA_RERANK_STUDY_2026-11-02.md)、[文字重排继续微调](QASPER_TEXT_RERANK_CONTINUATION_2026-11-02.md)。
