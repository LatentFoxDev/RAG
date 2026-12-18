# RAG 文档

## 使用

- [快速启动和代码结构](../README.md)
- [使用指南](USER_GUIDE.md)涵盖模型配置、检索问答、高级工具和备份。
- [模型权重恢复](../MODEL_WEIGHTS.md)
- [多模态检索](MULTIMODAL_RETRIEVAL.md)、[图文重排](MULTIMODAL_RERANKER.md)、[视觉证据问答](VISUAL_EVIDENCE_ANSWER_2026-11-04.md)

## 开发

- [API 契约](../API_CONTRACT.md)、[前端开发与浏览器测试](../frontend/README.md)
- [实现状态](IMPLEMENTATION_STATUS.md)、[验证报告](VALIDATION.md)、[课程设计](COURSE_PROJECT_DESIGN.md)
- [模型输出与截断处理](AGENT_RELIABILITY.md)、[逐条引用核验](CLAIM_EVIDENCE_AUDIT.md)

## 训练与评测

- [线性排序和 CrossEncoder 训练](TRAINING.md)、[整库训练和对照评测](TRAINING_CORPUS.md)、[排序实验教学](TEACHING_WALKTHROUGH.md)
- [历史对照评估](AGENT_EVALUATION.md)、[历史证据与 Agent 教学提纲](TEACHING_EVIDENCE_AGENT.md)
- [RAG 指标分析](RAG_METRIC_ASSESSMENT_2026-11-02.md)、[标准数据集评测](RAG_STANDARD_EVALUATION_2026-11-03.md)、[改进计划](RAG_UPGRADE_PLAN.md)

## 实验记录

这些报告记录各次实验的协议与结果。部分产物存放在报告指定的外部归档或个人实验目录。

如果冻结的实验协议记录了 Python 脚本的 SHA-256，续跑或核验时请使用生成该协议时的源码快照。代码排版也会改变文件的 SHA-256。使用当前源码开始新实验时，指定新的输出目录。

| 主题 | 记录 |
| --- | --- |
| 本地循证生成 | [底座筛选与 AIArena 存储核查](LOCAL_VLM_EXPERIMENTS.md)、[Qwen 实验与部署记录](LOCAL_VLM_GENERATOR_2026-12-02.md) |
| 词面、向量与监督重排 | [公开论文试验](EXPERIMENTS_2026-10-31.md)、[真实标签训练](EXPERIMENTS_SUPERVISED_2026-10-31.md)、[科研检索调研](SCIENTIFIC_RETRIEVAL_RESEARCH_2026-11-05.md)、[11 月 5 日实验](SCIENTIFIC_RETRIEVAL_EXPERIMENT_2026-11-05.md)、[11 月 6 日实验](SCIENTIFIC_RETRIEVAL_EXPERIMENT_2026-11-06.md) |
| QASPER 检索与生成 | [证据丢失诊断](QASPER_STAGE_DIAGNOSTICS.md)、[证据选择](QASPER_EVIDENCE_SELECTION.md)、[上下文向量](QASPER_CONTEXT_EMBEDDING.md)、[上下文检索分析](QASPER_CONTEXT_DEEPENING.md)、[候选差异](QASPER_CANDIDATE_DIFF_2026_11_01.md)、[端到端问答](QASPER_END_TO_END_2026_11_01.md) |
| QASPER 文字重排 | [重排基线](QASPER_RERANK_BASELINE.md)、[图文联合对照](QASPER_SPIQA_RERANK_STUDY_2026-11-02.md)、[文字重排续训](QASPER_TEXT_RERANK_CONTINUATION_2026-11-02.md)、[多难负例](QASPER_MULTI_HARD_DDP_2026-11-06.md)、[Hard20 续训](QASPER_HARD20_CONTINUATION_2026-11-06.md)、[析因实验](QASPER_FACTORIAL_RESULTS_2026-11-06.md) |
| 图文重排和 LoRA | [当前多模态重排](MULTIMODAL_RERANKER.md)、[两级重排历史实验](TEXT_BGE_QWEN_PIPELINE.md)、[多模态重排位置](MULTIMODAL_RERANK_PLACEMENT_2026-11-05.md)、[Qwen 图文重排](QWEN_VL_RERANKER_RUN_2026-11-02.md)、[Qwen 2B SPIQA](QWEN2B_SPIQA_EXPERIMENT_2026-11-04.md)、[Qwen 2B 未量化 LoRA](QWEN2B_UNQUANTIZED_LORA_2026-11-04.md)、[SciVQA 协议](SCIVQA_TEST_PROTOCOL_2026_11_01.md) |
| 重排教学与多卡训练 | [微调教学案例](RERANK_FINETUNING_TEACHING_CASE_2026-11-02.md)、[消融讲解](RERANK_ABLATION_EXPLAINED_2026-11-02.md)、[AIArena 调试](AIARENA_RERANK_DEBUG_2026-11-02.md)、[四卡训练诊断](FOUR_GPU_TRAINING_DIAGNOSIS_2026-11-02.md)、[四卡重排结果](FOUR_GPU_RERANK_RESULTS_2026-11-02.md) |
| 历史多跳检索实验 | [多跳检索实验](MULTI_HOP_RETRIEVAL_STUDY_2026-11-01.md) |
