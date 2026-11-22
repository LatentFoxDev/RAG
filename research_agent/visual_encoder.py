"""Pinned, local-only SigLIP 2 encoder for page and query images.

This optional module imports PyTorch only when the user enables visual search.
No remote code, implicit downloads, OCR, captions or generative model are used.
"""

from __future__ import annotations

import hashlib
import threading
from io import BytesIO
from pathlib import Path

import numpy as np

MODEL_NAME = "google/siglip2-base-patch16-512@a89f5c5093f902bf39d3cd4d81d2c09867f0724b"
WEIGHT_SHA256 = "fe0e601c625e69eed8e73500d39e9b6164403fe03db8048e87913c3cefbbb3fe"
MODEL_FILES = (
    "model.safetensors",
    "config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
)


class VisualModelError(RuntimeError):
    pass


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_identity(directory: str | Path) -> str:
    path = Path(directory)
    if any(not (path / name).is_file() for name in MODEL_FILES):
        raise VisualModelError("视觉模型文件不完整；请检查本地模型目录。")
    hashes = {name: _file_hash(path / name) for name in MODEL_FILES}
    if hashes["model.safetensors"] != WEIGHT_SHA256:
        raise VisualModelError("视觉模型权重与固定版本不一致，已拒绝加载。")
    identity = hashlib.sha256(
        "\n".join(f"{name}:{hashes[name]}" for name in MODEL_FILES).encode("utf-8")
    ).hexdigest()
    return f"{MODEL_NAME}#{identity}"


def normalize_vectors(vectors, expected_count: int) -> np.ndarray:
    try:
        values = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise VisualModelError("视觉模型返回的向量格式不正确。") from exc
    if values.ndim != 2 or values.shape[0] != expected_count or not 1 <= values.shape[1] <= 16384:
        raise VisualModelError("视觉模型返回的向量维度不正确。")
    if not np.isfinite(values).all():
        raise VisualModelError("视觉模型返回了非有限向量。")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms < 1e-12).any() or not np.isfinite(norms).all():
        raise VisualModelError("视觉模型返回了无效的零向量。")
    return values / norms


class VisualEncoder:
    def __init__(self, directory: str | Path, device: str = "auto"):
        fingerprint = model_identity(directory)
        try:
            import torch
            import transformers
            from PIL import __version__ as pillow_version
            from transformers import AutoImageProcessor, AutoModel, AutoTokenizer, SiglipProcessor

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise VisualModelError("当前环境没有可用的 CUDA；请检查显卡运行环境。")
            self.device = device
            self.dtype = torch.float16 if device == "cuda" else torch.float32
            self.torch = torch
            self.identity = (
                f"{fingerprint}|encoding=fast-tokenizer-slow-image-rgb-v2|device={device}|"
                f"torch={torch.__version__}|transformers={transformers.__version__}|pillow={pillow_version}"
            )
            tokenizer = AutoTokenizer.from_pretrained(
                str(directory), local_files_only=True, trust_remote_code=False, use_fast=True
            )
            image_processor = AutoImageProcessor.from_pretrained(
                str(directory), local_files_only=True, trust_remote_code=False, use_fast=False
            )
            self.processor = SiglipProcessor(image_processor=image_processor, tokenizer=tokenizer)
            self.model = (
                AutoModel.from_pretrained(
                    str(directory), local_files_only=True, trust_remote_code=False, dtype=self.dtype
                )
                .to(device)
                .eval()
            )
            vocabulary_size = int(self.model.config.text_config.vocab_size)
            special_ids = (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id)
            if len(tokenizer) > vocabulary_size or any(
                value is not None and not 0 <= value < vocabulary_size for value in special_ids
            ):
                raise VisualModelError("视觉模型分词器和词向量表不兼容。")
            self.max_tokens = int(self.model.config.text_config.max_position_embeddings)
            self.dimension = int(self.model.config.text_config.hidden_size)
            self.lock = threading.Lock()
        except VisualModelError:
            raise
        except Exception as exc:
            raise VisualModelError("无法加载本地视觉模型；请检查依赖、模型文件和显存。") from exc

    @staticmethod
    def _pooled(output):
        return output if hasattr(output, "shape") else output.pooler_output

    def encode_texts(self, texts: list[str]) -> tuple[np.ndarray, list[bool]]:
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("视觉检索的问题不能为空。")
        try:
            untruncated = self.processor.tokenizer(texts, padding=False, truncation=False)
            truncated = [len(ids) > self.max_tokens for ids in untruncated["input_ids"]]
            inputs = self.processor(
                text=texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            ).to(self.device)
            with self.lock, self.torch.inference_mode():
                features = self._pooled(self.model.get_text_features(**inputs)).float().cpu().numpy()
            return normalize_vectors(features, len(texts)), truncated
        except Exception as exc:
            raise VisualModelError("视觉模型无法编码检索问题。") from exc

    def encode_images(self, images: list[bytes]) -> np.ndarray:
        from PIL import Image

        if not images:
            raise ValueError("图片列表不能为空。")
        try:
            decoded = []
            for image in images:
                with Image.open(BytesIO(image)) as source:
                    if source.format not in {"PNG", "JPEG", "WEBP"} or getattr(source, "n_frames", 1) != 1:
                        raise ValueError("只支持单帧 PNG、JPEG 或 WebP 图片。")
                    if source.width * source.height > 20_000_000:
                        raise ValueError("图片像素过大，请缩小后重试。")
                    decoded.append(source.convert("RGB"))
            inputs = self.processor(images=decoded, return_tensors="pt").to(self.device, self.dtype)
            with self.lock, self.torch.inference_mode():
                features = self._pooled(self.model.get_image_features(**inputs)).float().cpu().numpy()
            return normalize_vectors(features, len(images))
        except ValueError:
            raise
        except Exception as exc:
            raise VisualModelError("视觉模型无法编码图片；请检查图片与显存。") from exc
