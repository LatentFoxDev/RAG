# ResearchAgent 模型权重备份

权重随本仓库的 `model-weights-20261122` Release 提供。分卷保留了原始文件字节和目录结构。`weights-manifest.json` 记录各分卷与文件的 SHA-256。

从仓库根目录运行以下命令。也可以从 Release 页面下载清单与所有 `researchagent-weights.tar.part-*` 文件，将它们放入同一个目录。

```powershell
gh release download model-weights-20261122 -R Humingyi101/ResearchAgent --pattern 'weights-manifest.json' --pattern 'researchagent-weights.tar.part-*' --dir .model-release
python scripts/restore_model_weights.py .model-release
```

恢复程序会逐文件校验 SHA-256，保留项目中已有的同内容文件。安装环境与启用服务的方法见 [README](README.md)。实验 LoRA 的旧配置可能记录训练主机上的基座路径。使用 2B 适配器时，将加载器的基座指向恢复后的 `models/Qwen3-VL-Reranker-2B-4bd860ac`。

## 模型来源与许可

| 模型 | 来源和许可 |
| --- | --- |
| 多语言 MiniLM | [sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)，Apache 2.0 |
| MS MARCO MiniLM | [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)，Apache 2.0 |
| ModernBERT Embed | [nomic-ai/modernbert-embed-base](https://huggingface.co/nomic-ai/modernbert-embed-base)，Apache 2.0 |
| SigLIP 2 | [google/siglip2-base-patch16-512](https://huggingface.co/google/siglip2-base-patch16-512)，Apache 2.0 |
| ColSmolVLM | [vidore/ColSmolVLM-Instruct-500M-base](https://huggingface.co/vidore/ColSmolVLM-Instruct-500M-base)，模型卡注明视觉语言基座为 Apache 2.0、适配器为 MIT。本地适配器的配置指向仓库内恢复的基座目录。 |
| Qwen 图文重排 | [Qwen3-VL-Reranker-2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B) 和 [Qwen3-VL-Reranker-8B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-8B)，Apache 2.0。备份包含本地 2B 权重和现存的实验适配器。 |
| BGE 文本重排 | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3)，Apache 2.0。实验检查点记录见 `artifacts` 对应路径和项目文档。 |

第三方许可文本见 [`third_party/model-licenses`](third_party/model-licenses)。项目源码的权利与第三方模型许可分别适用。DeepSeek Flash 由 API 提供，启动服务时需要自己的凭据。
