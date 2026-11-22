# Qwen3-VL 多模态重排

## 2026-11-04：本机 2B 接入与 8B 量化副本

当前本机工作台配置使用固定版本的 `Qwen/Qwen3-VL-Reranker-2B`，在 CUDA 上以 bitsandbytes NF4 加载。工作台仍使用**原始 2B 模型**。另已完成 SPIQA 数据上的 2B LoRA 微调及对照；由于目前尚无足够证据证明微调权重稳定优于原始模型，没有自动切换，详见[微调实验报告](QWEN2B_SPIQA_EXPERIMENT_2026-11-04.md)。2B 与 ColSmol 在本机 RTX 3050 Laptop 4 GiB 上完成过一次隔离的两页真实 PDF 联调，两个页面均由 2B 成功重排，PyTorch 峰值已分配显存约 2.72 GB；另检查了连续查询和新增 PDF 的页面建索引。以上不是质量评测，也不保证任意页面尺寸或并发负载都能运行。

后续也从未量化的原始 BF16 基座分别训练了 BF16、FP32 两种 LoRA；在现有测试集上仍未证明有稳定增益，实验详情见[原始基座 LoRA 报告](QWEN2B_UNQUANTIZED_LORA_2026-11-04.md)。

2B 源权重下载并核对了官方固定版本、大小与 SHA-256。按需准备到一个由脚本管理的新目录：

```powershell
python -m pip install -e ".[multimodal,multimodal-quantization]"
python -m scripts.prepare_qwen2b_reranker
```

已下载时可用 `python -m scripts.prepare_qwen2b_reranker --verify-only` 重新核验。推理不会自动下载模型；源权重约 4.26 GB，运行时量化不缩小源文件。下列设置让现有“智能检索”自动使用 2B：

```dotenv
RESEARCH_MULTIMODAL_RERANKER_URL=
RESEARCH_MULTIMODAL_RERANKER_PATH=models/Qwen3-VL-Reranker-2B-4bd860ac
RESEARCH_MULTIMODAL_RERANKER_DEVICE=cuda
RESEARCH_MULTIMODAL_RERANKER_QUANTIZATION=nf4
RESEARCH_MULTIMODAL_RERANKER_BATCH_SIZE=1
RESEARCH_IMAGE_VISUAL_DEVICE=cpu
RESEARCH_CROSS_ENCODER_ALLOW_FALLBACK=true
```

该模式将图像处理面积限制在约 36 万像素以控制显存，整页中的细小图表或文字可能丢失，需要真实任务评估。本机设置 `RESEARCH_IMAGE_VISUAL_DEVICE=cpu`：附图相似度模型 SigLIP 使用 CPU，ColSmol 和 2B 仍按各自配置使用 GPU；这一设置已通过附图的真实浏览器测试，但附图索引可能较慢。其他显存充足的机器可设为 `inherit` 继承 `RESEARCH_VISUAL_DEVICE`。`RESEARCH_CROSS_ENCODER_ALLOW_FALLBACK=true` 可在文字 BGE 服务失败时让统一检索继续使用文字召回排序，并在响应的警告和 `trace.text_rerank` 中明确标记失败；默认值是 `false`。文字 BGE 服务恢复时仍先运行文字重排，循证问答入口保持原有行为。

已保留原始 8B，并另外生成 `models/Qwen3-VL-Reranker-8B-NF4-b212dc8c`：368 个线性层使用 NF4 双重量化，其余权重保留原精度。权重分片从约 17.53 GB 减至约 6.38 GB；由于原始权重仍保留，生成副本本身不会释放磁盘空间。19 个输出分片和量化状态已校验，文字层与视觉层各抽取一个张量完成读取后反量化检查；同一转换流程在小型 Qwen 模型上重新加载，五个图文打分与运行时 NF4 量化完全一致。**完整 8B 量化模型尚未在足够显存的设备上整体加载或评估效果。**

重新检查量化分片可运行 `python -m scripts.verify_qwen_vl_nf4 --model-dir models/Qwen3-VL-Reranker-8B-NF4-b212dc8c`。复制模型后若只有时间戳变化，添加 `--refresh-timestamps`；脚本会先逐个校验分片 SHA-256，再更新本地时间戳记录。

加载已经量化的 8B 目录时，将 `RESEARCH_MULTIMODAL_RERANKER_QUANTIZATION` 设为 `none`，模型配置会自动启用已有的 NF4 权重；不要再次指定运行时量化。该模型仍大于本机 4 GiB 显存，完整推理需要资源更充足的设备。

需要重新转换时使用不存在的新输出目录；程序逐张量转换并保留源模型：

```powershell
python -m scripts.quantize_qwen_vl_nf4 --source models/Qwen3-VL-Reranker-8B-b212dc8c --output models/新的8B量化目录 --device cuda:0
```

以下 8B 部分保留供服务器部署及历史实验复现。

统一检索在文字与页面视觉结果融合、可选补检结束后，对候选执行多模态重排，再返回最终结果。默认重排前 20 条候选，且至少覆盖请求的返回条数；可用环境变量调整到 1–100。PDF 候选输入为原始页面渲染图及其文字，无法映射到 PDF 页的候选只输入文字。图片查询也作为模型输入。模型可以运行在本机，也可以通过 SSH 隧道使用远程 GPU；后者会将问题和候选页面图片及文字发送给远程重排服务。

每个结果保留 `retrieval_rank`、`retrieval_score` 和 `rerank_score`，分数是模型输出的排序分数，不是证据正确率。接口 `trace.multimodal_rerank` 说明是否执行、候选总数、其中有图片的页数与耗时。模型未启用、没有候选或重排失败都不会被描述成成功；失败时返回原融合排序并显示提示。重排只处理候选窗口，不能找回召回阶段未找到的证据。

## 模型准备

需要足够的本地磁盘空间、网络和 `huggingface_hub`。以下命令显式下载固定版本的 8B 权重约 17.6 GB，逐个按官方元数据验证 SHA-256；运行时不会自动下载。脚本只续传自己建立的目录，不覆盖其他已有目录。

```powershell
python scripts/prepare_qwen_vl_reranker.py
```

若大文件连接不稳定，可以用可信的 HTTPS 镜像进行分段续传，例如在 PowerShell 中设置 `$env:HF_ENDPOINT = 'https://hf-mirror.com'` 后运行 `python scripts/prepare_qwen_vl_reranker.py --range-endpoint https://hf-mirror.com`。权重仍以官方 Hugging Face 固定版本的 SHA-256 为准。下载完成的项目托管目录会生成校验记录；搬运后若文件时间或大小改变，可以运行 `python scripts/verify_qwen_vl_offline.py --model-dir <模型目录>` 离线校验此固定版本。未校验完成的权重不会被加载。

固定版本的上游 `modules.json` 引用 `1_CausalScoreHead`，但仓库提供的配置目录为 `1_LogitScore`。准备脚本会先核对这两个上游文件的 Git 对象哈希，再把打分配置复制到引用的位置；原始文件保留。已有不同内容时脚本会停止，不会覆盖。

默认路径是 `models/Qwen3-VL-Reranker-8B-b212dc8c`。其他机器使用 `--model-dir` 选择模型路径。依赖安装在独立虚拟环境中：首先确保该环境有适合 GPU 的 PyTorch，再执行 `pip install -e ".[multimodal]"`。现有项目的旧版 Sentence Transformers 环境不一定支持 Qwen 的多模态输入；应验证实际安装的是项目 `multimodal` 依赖版本。不要用 CPU 版 PyTorch 覆盖已经准备好的 CUDA 环境。

在 `.env` 或启动进程环境中配置：

```dotenv
RESEARCH_MULTIMODAL_RERANKER_PATH=models/Qwen3-VL-Reranker-8B-b212dc8c
RESEARCH_MULTIMODAL_RERANKER_DEVICE=cuda
RESEARCH_MULTIMODAL_RERANKER_CANDIDATES=20
RESEARCH_MULTIMODAL_RERANKER_BATCH_SIZE=1
```

若从非项目目录启动，建议将模型目录配置为绝对路径。模型只接受本地目录、safetensors 权重，不启用远程代码。CUDA 支持 BF16 时优先使用 BF16，否则使用 FP16；CPU 使用 FP32。8B 原始权重预计需要至少 24GB 级别 GPU 才值得尝试；实际峰值受文本长度、页面分辨率、批量和其他常驻模型影响，需在目标机器上实测。本机 4GB 显存无法完整加载；显存不足时会明确提示并退回原检索结果。分数对不同模型没有直接可比性。

## 使用远程 GPU

服务器需要项目代码、多模态依赖、已校验的模型，以及空闲的 CUDA 显卡。先在服务器进入项目目录，交互式输入自行生成的强随机令牌（至少 16 个无空格的 ASCII 字符），再启动仅监听服务器回环地址的服务：

```bash
read -rsp '重排服务令牌: ' RESEARCH_RERANK_SERVICE_TOKEN; echo
export RESEARCH_RERANK_SERVICE_TOKEN
python -m research_agent.reranker_service --model-dir models/Qwen3-VL-Reranker-8B-b212dc8c --device cuda:0 --port 8894
```

若要显式使用本次实验训练的 LoRA，在同一条服务命令后追加 `--adapter-dir <本地适配器目录>`，并在该环境安装与 Sentence Transformers 兼容的 `peft`。适配器目录必须包含本地 `adapter_config.json` 和 `adapter_model.safetensors`，且应来自同一基座模型；不设置该参数时继续使用原始基座。训练期间使用 NF4 量化和 LoRA，这里的常规服务仍以 BF16/FP16 加载基座并叠加适配器，不等同于训练时的量化推理。适配器的图表裁剪实验效果不能直接当作真实 PDF 整页效果。

在运行工作台的电脑上，另开终端建立 SSH 隧道，并保持该终端打开：

```powershell
ssh -N -L 8894:127.0.0.1:8894 -p <SSH端口> <用户名>@<服务器地址>
```

Windows 也可以在项目目录执行 `powershell -File scripts/connect_remote_reranker.ps1 -ServerName <服务器地址> -SshPort <SSH端口> -LocalPort 8894 -RemotePort 8894`；脚本不会保存 SSH 密码，不会停止占用端口的其他进程。

本机 `.env` 填入以下值（令牌与服务器一致，不要提交或分享），然后重启工作台：

```dotenv
RESEARCH_MULTIMODAL_RERANKER_URL=http://127.0.0.1:8894
RESEARCH_MULTIMODAL_RERANKER_TOKEN=<同一个令牌>
```

远程地址必须为本机回环地址，远程服务也只绑定 `127.0.0.1`，两端通过 SSH 加密隧道传输；服务需要令牌认证，不保存请求中的问题和图片。远程配置优先于本地模型路径。首次请求会加载模型，节点回收或隧道断开后须重新启动；不可用时界面会提示并保留原排序。不要将 SSH 隧道或服务绑定到公网。

## 最小推理检查

安装环境和权重后，可在目标 GPU 上运行：

```powershell
python scripts/smoke_qwen_vl_reranker.py --model-dir models/Qwen3-VL-Reranker-8B-b212dc8c --device cuda
```

该命令用合成的彩色图片检查文字查询、图片查询和文本／图文候选的打分接口，输出耗时与峰值显存；**它不是检索质量测试**。真正评估需固定候选集合，比较融合排序与重排后的 Recall@K、MRR/NDCG、图表类证据保留和推理成本，并按论文划分数据。当前模块没有给回答模型增加视觉理解或自动生成图表答案。

## 真实页面小样本检查

`scripts/probe_qwen_vl_vidore.py` 可以读取项目已保存的 ViDoRe V3 计算机科学数据和旧实验结果，固定抽取 5 个含视觉类型标注的问题，对同一批前 5 个候选分别记录重排前后排序与耗时。运行环境还需安装 `pyarrow`；数据集和旧结果须事先存在，脚本不会自动下载；输出目录必须是新目录。示例（当前终端内令牌取自你自行保管的文件）：

```powershell
$env:RESEARCH_TEST_RERANKER_TOKEN = (Get-Content -Raw -LiteralPath '<本机令牌文件>').Trim()
python scripts/probe_qwen_vl_vidore.py --server http://127.0.0.1:18894 --model-label Qwen3-VL-Reranker-8B --output artifacts/vidore-qwen-pilot
```

该检查的候选来自此前保存的 BM25 + SigLIP 融合，并非当前工作台 BM25 + 语义向量 + ColSmol 工作流的完整候选。数据是以前已看过的英文测试集，问题数很少，未标注页在计算指标时按零计分；因此仅用于检查真实页面输入和观察个例，不能用来宣称真实场景的整体提升。协议、固定问题 ID、页面哈希和逐题分数写入输出目录。用于严肃比较时，应重新冻结当前工作台生成的候选，在按论文隔离的、未参与调参的数据上扩大样本，并报告未标注候选的人工复核及成本。
