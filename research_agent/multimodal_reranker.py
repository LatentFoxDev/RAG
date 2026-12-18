"""Qwen3-VL reranking over project-scoped PDF pages and text candidates."""

from __future__ import annotations

import base64
import json
import math
from collections import OrderedDict
from io import BytesIO
from pathlib import Path
from time import perf_counter

from PIL import Image

from .multimodal import _checked_asset, render_page

PROMPT = "Retrieve document pages or passages relevant to the user's research question."
MAX_DOCUMENT_CHARS = 4000
RENDER_BATCH_SIZE = 4


class MultimodalRerankerError(RuntimeError):
    """A safe, user-facing failure during local multimodal reranking."""


def _validate_checkpoint(model_path: str) -> tuple[Path, int]:
    """Require a local Qwen3-VL Sentence Transformers checkpoint and all weight shards."""
    try:
        path = Path(model_path).resolve(strict=True)
        if not path.is_dir():
            raise ValueError("模型路径不是目录")
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        modules = json.loads((path / "modules.json").read_text(encoding="utf-8"))
        sentence_config = json.loads((path / "config_sentence_transformers.json").read_text(encoding="utf-8"))
        transformer_config = json.loads((path / "sentence_bert_config.json").read_text(encoding="utf-8"))
        if (
            not isinstance(config, dict)
            or config.get("model_type") != "qwen3_vl"
            or not isinstance(modules, list)
        ):
            raise ValueError("不是 Qwen3-VL 重排模型")
        if not isinstance(sentence_config, dict) or sentence_config.get("model_type") != "CrossEncoder":
            raise ValueError("不是 CrossEncoder 检查点")
        if (
            not isinstance(transformer_config, dict)
            or transformer_config.get("transformer_task") != "any-to-any"
        ):
            raise ValueError("缺少多模态输入配置")
        if not {"text", "image"}.issubset(transformer_config.get("modality_config", {})):
            raise ValueError("模型没有声明图文输入")
        score_modules = [
            module
            for module in modules
            if isinstance(module, dict) and "LogitScore" in str(module.get("type", ""))
        ]
        if len(score_modules) != 1:
            raise ValueError("缺少重排打分模块")
        score_path = score_modules[0].get("path")
        if (
            not isinstance(score_path, str)
            or Path(score_path).name != score_path
            or not (path / score_path / "config.json").is_file()
        ):
            raise ValueError("重排打分模块配置缺失")
        index = path / "model.safetensors.index.json"
        if index.is_file():
            manifest = json.loads(index.read_text(encoding="utf-8"))
            names = set(manifest["weight_map"].values())
        else:
            names = {"model.safetensors"}
        if not names or any(not isinstance(name, str) or Path(name).name != name for name in names):
            raise ValueError("模型权重清单无效")
        sizes = [(path / name).stat().st_size for name in names]
        if any(not name.endswith(".safetensors") for name in names) or any(size <= 0 for size in sizes):
            raise ValueError("模型权重不完整")
        if (path / ".research-agent-download.json").exists():
            downloaded = json.loads((path / ".research-agent-download.json").read_text(encoding="utf-8"))
            verified = json.loads((path / ".research-agent-verified.json").read_text(encoding="utf-8"))
            recorded = verified.get("weights", {})
            if any(verified.get(key) != downloaded.get(key) for key in ("repo", "revision")):
                raise ValueError("模型下载和校验版本不一致")
            if set(recorded) != names or any(
                recorded[name]["size"] != (path / name).stat().st_size
                or recorded[name]["mtime_ns"] != (path / name).stat().st_mtime_ns
                for name in names
            ):
                raise ValueError("模型下载尚未完成或权重大小发生变化")
        quantized_marker = path / ".research-agent-quantized.json"
        if quantized_marker.is_file():
            recorded = json.loads(quantized_marker.read_text(encoding="utf-8"))
            if not isinstance(recorded, dict) or not isinstance(recorded.get("weights"), dict):
                raise ValueError("量化模型校验记录无效。")
            weights = recorded["weights"]
            if (
                recorded.get("quantization") != "bitsandbytes-nf4-double"
                or set(weights) != names
                or any(
                    weights[name]["size"] != (path / name).stat().st_size
                    or weights[name]["mtime_ns"] != (path / name).stat().st_mtime_ns
                    for name in names
                )
            ):
                raise ValueError("量化模型文件缺失或发生变化，请重新校验。")
        return path, sum(sizes)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
        raise MultimodalRerankerError("多模态重排模型文件缺失或格式不正确，请检查本地模型目录。") from exc


def _validate_adapter(adapter_path: str) -> Path:
    """Accept only an explicit local LoRA adapter with safetensors weights."""
    try:
        path = Path(adapter_path).resolve(strict=True)
        config_path = path / "adapter_config.json"
        weights = path / "adapter_model.safetensors"
        if (
            not path.is_dir()
            or not config_path.is_file()
            or config_path.stat().st_size > 1_000_000
            or not weights.is_file()
            or weights.stat().st_size <= 0
        ):
            raise ValueError("适配器文件不完整")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("peft_type") != "LORA":
            raise ValueError("不是 LoRA 适配器")
        return path
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        raise MultimodalRerankerError("多模态 LoRA 适配器文件缺失或格式不正确。") from exc


class QwenVLReranker:
    """Load a trusted local Qwen3-VL model lazily; never download or run remote code."""

    identity = "Qwen3-VL-Reranker"

    def __init__(
        self,
        model_path: str,
        device: str = "cuda",
        batch_size: int = 1,
        adapter_dir: str | None = None,
        *,
        quantization: str = "none",
    ):
        if quantization not in ("none", "nf4"):
            raise ValueError("多模态重排量化方式只支持 none 或 nf4。")
        self.path, self.weight_bytes = _validate_checkpoint(model_path)
        if quantization == "nf4" and (self.path / ".research-agent-quantized.json").is_file():
            raise ValueError("该检查点已经量化，请将运行时量化设置为 none。")
        self.adapter = _validate_adapter(adapter_dir) if adapter_dir else None
        self.identity = f"Qwen3-VL-Reranker ({self.path.name})" + (
            f" + LoRA ({self.adapter.name})" if self.adapter else ""
        )
        if quantization != "none":
            self.identity += f" + {quantization.upper()}"
        self.device = device
        self.batch_size = batch_size
        self.quantization = quantization
        self.model = None

    def _load(self):
        if self.model is not None:
            return self.model
        try:
            import torch
            from sentence_transformers import CrossEncoder

            dtype = torch.float32
            if self.quantization == "nf4" and not self.device.startswith("cuda"):
                raise MultimodalRerankerError("NF4 多模态重排需要 CUDA 设备。")
            if self.device.startswith("cuda"):
                if not torch.cuda.is_available():
                    raise MultimodalRerankerError("未检测到可用的 CUDA 显卡，无法加载多模态重排模型。")
                cuda_device = torch.device(self.device)
                # Release unused allocations left by the preceding visual search before measuring free memory.
                with torch.cuda.device(cuda_device):
                    torch.cuda.empty_cache()
                free, _ = torch.cuda.mem_get_info(cuda_device)
                # Keep bounded headroom; actual image inference can still exceed it.
                headroom = max(512_000_000, min(1_500_000_000, self.weight_bytes // 10))
                # NF4 reduces linear weights, while embeddings and vision layers need extra space.
                estimated_weights = (
                    self.weight_bytes if self.quantization == "none" else int(self.weight_bytes * 0.35)
                )
                if free < estimated_weights + headroom:
                    raise MultimodalRerankerError(
                        "显卡空闲显存不足以加载多模态重排模型，请使用更大显存的设备。"
                    )
                # Qwen is trained in BF16; prefer its wider numeric range when the selected GPU supports it.
                with torch.cuda.device(cuda_device):
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            model_kwargs = {"torch_dtype": dtype, "use_safetensors": True}
            extra_kwargs = {}
            if self.quantization == "nf4":
                from transformers import BitsAndBytesConfig

                device_index = torch.device(self.device).index
                if device_index is None:
                    device_index = torch.cuda.current_device()
                model_kwargs.update(
                    quantization_config=BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=dtype,
                    ),
                    device_map={"": device_index},
                )
            if self.quantization == "nf4" or (self.path / ".research-agent-quantized.json").is_file():
                # Bound page-image tokens on smaller GPUs. This may lose small chart text.
                extra_kwargs["processor_kwargs"] = {"min_pixels": 28 * 28, "max_pixels": 600 * 600}
            model = CrossEncoder(
                str(self.path),
                device=self.device,
                local_files_only=True,
                trust_remote_code=False,
                max_length=8192,
                model_kwargs=model_kwargs,
                **extra_kwargs,
            )
            if not model.supports("image"):
                raise MultimodalRerankerError("当前重排模型或依赖不支持图片输入。")
            if self.adapter:
                model.load_adapter(str(self.adapter), is_trainable=False)
                model.eval()
            self.model = model
            return model
        except MultimodalRerankerError:
            raise
        except ImportError as exc:
            if self.quantization == "nf4":
                raise MultimodalRerankerError(
                    "缺少 NF4 量化依赖，请安装 multimodal-quantization extra。"
                ) from exc
            raise MultimodalRerankerError("缺少多模态重排依赖，请安装项目的 multimodal 依赖。") from exc
        except Exception as exc:
            raise MultimodalRerankerError("多模态重排模型加载失败，请检查依赖版本、模型文件及显存。") from exc

    def predict(self, query, documents):
        try:
            scores = self._load().predict(
                [(query, document) for document in documents],
                prompt=PROMPT,
                batch_size=self.batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            return scores.tolist() if hasattr(scores, "tolist") else list(scores)
        except MultimodalRerankerError:
            raise
        except Exception as exc:
            raise MultimodalRerankerError("多模态重排推理失败，请检查显存和图片输入。") from exc


class RemoteQwenVLReranker:
    """Send bounded, in-memory image/text pairs to an explicitly configured SSH tunnel."""

    identity = "Qwen3-VL-Reranker (远程服务)"

    def __init__(self, url: str, token: str):
        if not token:
            raise MultimodalRerankerError("远程多模态重排服务缺少访问令牌。")
        self.url, self.token = url, token

    @staticmethod
    def _encode(value):
        encoded = {}
        if value.get("text"):
            encoded["text"] = value["text"]
        if value.get("image") is not None:
            buffer = BytesIO()
            value["image"].save(buffer, format="PNG", compress_level=3)
            raw = buffer.getvalue()
            if len(raw) > 12 * 1024 * 1024:
                raise MultimodalRerankerError("发送给远程重排服务的图片过大。")
            encoded["image_base64"] = base64.b64encode(raw).decode("ascii")
        return encoded

    def predict(self, query, documents):
        import httpx

        try:
            payload = {"query": self._encode(query), "documents": [self._encode(item) for item in documents]}
            with httpx.Client(timeout=300, trust_env=False) as client:
                response = client.post(
                    f"{self.url}/score", json=payload, headers={"Authorization": f"Bearer {self.token}"}
                )
                response.raise_for_status()
                body = response.json()
            if (
                not isinstance(body, dict)
                or not isinstance(body.get("scores"), list)
                or not isinstance(body.get("model"), str)
                or not 1 <= len(body["model"]) <= 200
            ):
                raise ValueError("invalid response")
            self.identity = f"{body['model']}（远程服务）"
            return body["scores"]
        except MultimodalRerankerError:
            raise
        except (httpx.HTTPError, ValueError, OSError) as exc:
            raise MultimodalRerankerError(
                "远程多模态重排服务不可用，请检查 SSH 隧道、令牌和服务器。"
            ) from exc


def rerank_candidates(store, project_id, query, query_image, candidates, pages, reranker, *, limit):
    """Rerank the entire candidate window atomically, retaining original ranks and sources."""
    started = perf_counter()
    if not candidates:
        return [], {"status": "not_run", "reason": "no_candidates", "candidates": 0}
    page_map = {page["id"]: page for page in pages}
    page_count = 0
    assets = OrderedDict()
    documents = []
    scores = []
    query_input = {}
    if query:
        query_input["text"] = query
    if query_image:
        with Image.open(BytesIO(query_image)) as image:
            image.load()
            query_input["image"] = image.convert("RGB")

    def score_batch():
        if not documents:
            return
        try:
            batch_scores = reranker.predict(query_input, documents)
            if len(batch_scores) != len(documents):
                raise ValueError("score count mismatch")
            if any(isinstance(score, bool) or not isinstance(score, (int, float)) for score in batch_scores):
                raise ValueError("non-numeric score")
            values = [float(score) for score in batch_scores]
            if not all(math.isfinite(score) for score in values):
                raise ValueError("non-finite score")
            scores.extend(values)
            documents.clear()
        except MultimodalRerankerError:
            raise
        except Exception as exc:
            raise MultimodalRerankerError("多模态重排结果无效，已保留原检索排序。") from exc

    for item in candidates:
        title = item.get("title", "")[:500]
        if item.get("kind") == "page":
            page = page_map.get(item.get("id"))
            if not page or (item.get("document_id"), item.get("page_number")) != (
                page["document_id"],
                page["page_number"],
            ):
                raise MultimodalRerankerError("重排候选页面无法在当前课题中核实。")
            doc_id = page["document_id"]
            if doc_id not in assets:
                if len(assets) >= 2:
                    assets.popitem(last=False)
                assets[doc_id] = _checked_asset(store, project_id, doc_id)
            assets.move_to_end(doc_id)
            if assets[doc_id]["sha256"] != page["pdf_sha256"]:
                raise MultimodalRerankerError("重排期间 PDF 原件发生变化，请重试。")
            raw_image = render_page(assets[doc_id]["pdf"], page["page_number"])
            with Image.open(BytesIO(raw_image)) as image:
                image.load()
                rendered = image.convert("RGB")
            page_count += 1
            excerpts = "\n\n".join(evidence["quote"] for evidence in item.get("text_evidence", ()))
            text = excerpts or item.get("quote") or page.get("text", "")
            documents.append({"text": f"{title}\n{text[:MAX_DOCUMENT_CHARS]}", "image": rendered})
        elif item.get("kind") == "chunk":
            text = item.get("text", "")[:MAX_DOCUMENT_CHARS]
            documents.append({"text": f"{title}\n{text}"})
        else:
            raise MultimodalRerankerError("重排候选类型无效。")
        if len(documents) >= RENDER_BATCH_SIZE:
            score_batch()
    score_batch()
    ranked = [
        {
            **item,
            "retrieval_score": item["score"],
            "retrieval_rank": rank,
            "rerank_score": score,
            "score": score,
        }
        for rank, (item, score) in enumerate(zip(candidates, scores, strict=True), 1)
    ]
    ranked.sort(key=lambda item: (-item["rerank_score"], item["retrieval_rank"]))
    return ranked[:limit], {
        "status": "completed",
        "model": reranker.identity,
        "candidates": len(candidates),
        "page_candidates": page_count,
        "elapsed_ms": round((perf_counter() - started) * 1000),
    }
