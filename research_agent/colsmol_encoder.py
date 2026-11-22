"""Local ColSmol late-interaction encoder; fixed safe weights and offline loading."""

from __future__ import annotations

import hashlib
import json
import threading
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .config import ROOT
from .visual_encoder import VisualModelError, _file_hash

ADAPTER_WEIGHT_SHA = "8f9d12efede94dc2793a2524694d66f638cd0f818f7b15aef769de0336a8e9cc"
PROJECTION_SHA = "5988f2cecc74b52c6e4280ff479add5a045f66836e7c9c5a64dbf015fee42e4b"
BASE_WEIGHT_SHA = "372c77891315124fa1de5f6b75b370e1a2240c5b323334d54018df1045ad9177"
CANONICAL_ADAPTER_CONFIG_SHA = "44696e94dd4c1511e8598f5ae9ba159445432204ee68c6a70cc0c03d610a849d"
PINNED_CONFIG_HASHES = {
    "adapter/1_Dense/config.json": "392f9c5a59f5078f834e643b7c817308a4163e1ac1340d011420a97739139d27",
    "adapter/2_Normalize/config.json": "6d5d8f9c53fc983daed09cbfd278701b293a629a6906630ee6ae18f5d07cfe2a",
    "adapter/3_MultiVectorMask/config.json": "2cee71b59d303d7779fe6a866f30fc5a4024b6ccd0c22c375b27c3bb0d55a898",
    "adapter/modules.json": "2b09d169b37950de5f82f835269c17883c6773d5325e6d8c6546ecf86dcc4477",
    "adapter/sentence_bert_config.json": "e76077cf1cd01068157fa3d78f3fa7e65bffee31f001351ad831d80d8fb00779",
    "adapter/config_sentence_transformers.json": "c3a2a1df7c1c887e66d617d8eeb96c125df47d73d189068b9b4ee74d728ff6b2",
    "adapter/preprocessor_config.json": "6cb6e36d6fcb88ca1502c4a26750715dc3e7dedddc9a8f17b27d8d167d1457e7",
    "adapter/processor_config.json": "e7bff42da73ae9eec9042ef20e066e11f1ee20f025358ff79131e3c0fb549b46",
    "adapter/tokenizer.json": "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a",
    "adapter/tokenizer_config.json": "f0520bf7708e661c247cfcf0002f3378aaa406578258251f0215c12d69148dda",
    "adapter/special_tokens_map.json": "aa0ff906077086dfa9734a7f97f68c825877a48f9468807be65504495cdeef09",
    "adapter/added_tokens.json": "74135b8664b56088c0006f1c8e848d79a8eba003411f72ebf1dc2ee96227be3a",
    "adapter/vocab.json": "82b84012e3add4d01d12ba14442026e49b8cbbaead1f79ecf3d919784f82dc79",
    "adapter/merges.txt": "0b54e8aa4e53d5383e2e4bc635a56b43f9647f7b13832d5d9ecd8f82dac4f510",
    "adapter/chat_template.jinja": "9e6a479b8d92b445c22f8c510a3df862ba14f4c18c7a02a6365e380d73f45ece",
    "adapter/additional_chat_templates/sentence_transformers.jinja": "152e632ea5565a331da7674eef9d1ee483bbb38cc4770f1ecbd4826bb05147dc",
    "base/config.json": "c70a1d5ef99e6baf661754a30c875ce5eb337ebc9366a7df0ec930316724c7da",
}
ADAPTER_FILES = (
    "1_Dense/model.safetensors",
    "1_Dense/config.json",
    "2_Normalize/config.json",
    "3_MultiVectorMask/config.json",
    "adapter_model.safetensors",
    "adapter_config.json",
    "modules.json",
    "sentence_bert_config.json",
    "config_sentence_transformers.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "additional_chat_templates/sentence_transformers.jinja",
)


def _identity(adapter_dir: Path, base_dir: Path):
    entries = [(f"adapter/{name}", adapter_dir / name) for name in ADAPTER_FILES]
    entries += [
        ("base/config.json", base_dir / "config.json"),
        ("base/model.safetensors", base_dir / "model.safetensors"),
    ]
    if any(not path.is_file() for _, path in entries):
        raise VisualModelError("文档视觉模型文件不完整。")
    hashes = {name: _file_hash(path) for name, path in entries}
    if any(hashes[name] != expected for name, expected in PINNED_CONFIG_HASHES.items()):
        raise VisualModelError("文档视觉模型配置与固定版本不一致，已拒绝加载。")
    if (
        hashes["adapter/adapter_model.safetensors"] != ADAPTER_WEIGHT_SHA
        or hashes["adapter/1_Dense/model.safetensors"] != PROJECTION_SHA
        or hashes["base/model.safetensors"] != BASE_WEIGHT_SHA
    ):
        raise VisualModelError("文档视觉模型权重校验失败，已拒绝加载。")
    try:
        config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VisualModelError("文档视觉适配器配置无法读取。") from exc
    if not isinstance(config, dict):
        raise VisualModelError("文档视觉适配器配置格式无效。")
    relative_base = config.get("base_model_name_or_path")
    canonical = {key: value for key, value in config.items() if key != "base_model_name_or_path"}
    canonical_hash = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if canonical_hash != CANONICAL_ADAPTER_CONFIG_SHA:
        raise VisualModelError("文档视觉适配器配置与固定版本不一致。")
    if not isinstance(relative_base, str) or (ROOT / relative_base).resolve() != base_dir.resolve():
        raise VisualModelError("文档视觉模型的本地基础模型路径不匹配。")
    if Path.cwd().resolve() != ROOT.resolve() or Path(relative_base).is_absolute():
        raise VisualModelError("请从项目目录启动文档视觉模型。")
    digest = hashlib.sha256("\n".join(f"{k}:{v}" for k, v in sorted(hashes.items())).encode()).hexdigest()
    return f"vidore/colSmol-500M@0aaa9726+base@650243e9#{digest}"


def validate_multivector(value, *, maximum=4096):
    try:
        array = np.asarray(value, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise VisualModelError("文档多向量格式无效。") from exc
    if array.ndim != 2 or not 1 <= array.shape[0] <= maximum or array.shape[1] != 128:
        raise VisualModelError("文档多向量维度或长度无效。")
    if not np.isfinite(array).all() or not np.any(array):
        raise VisualModelError("文档多向量包含无效数值。")
    return array


class ColSmolEncoder:
    def __init__(self, adapter_dir: str | Path, base_dir: str | Path, device: str = "auto"):
        adapter_dir, base_dir = Path(adapter_dir), Path(base_dir)
        fingerprint = _identity(adapter_dir, base_dir)
        try:
            import sentence_transformers
            import torch
            import transformers
            from sentence_transformers import MultiVectorEncoder

            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cuda" and not torch.cuda.is_available():
                raise VisualModelError("文档视觉模型需要可用 CUDA，或请选择 CPU。")
            self.device, self.torch = device, torch
            dtype = torch.float16 if device == "cuda" else torch.float32
            self.identity = (
                f"{fingerprint}|encoding=multivector-v1|device={device}|torch={torch.__version__}|"
                f"transformers={transformers.__version__}|sentence-transformers={sentence_transformers.__version__}"
            )
            # Keep the adapter path local; loading weights never fetches remote code or data.
            relative_adapter = str(adapter_dir.resolve().relative_to(ROOT.resolve()))
            self.model = MultiVectorEncoder(
                relative_adapter,
                device=device,
                local_files_only=True,
                trust_remote_code=False,
                model_kwargs={"dtype": dtype},
            )
            tokenizer = self.model[0].tokenizer
            embedding_size = self.model[0].auto_model.get_input_embeddings().num_embeddings
            special_ids = (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id)
            if len(tokenizer) > embedding_size or any(
                value is not None and not 0 <= value < embedding_size for value in special_ids
            ):
                raise VisualModelError("文档模型分词器和词向量表不兼容。")
            from .learning.scivqa_colsmol_eval import check_adapter

            self.weight_check = check_adapter(self.model, adapter_dir)
            self.lock = threading.RLock()
        except VisualModelError:
            raise
        except Exception as exc:
            raise VisualModelError("文档视觉模型加载失败，请检查模型依赖、路径和显存。") from exc

    def encode_images(self, images: list[bytes]) -> list[np.ndarray]:
        decoded = []
        try:
            for image in images:
                with Image.open(BytesIO(image)) as source:
                    if (
                        source.format not in {"PNG", "JPEG", "WEBP"}
                        or source.width * source.height > 20_000_000
                    ):
                        raise ValueError("页面图片格式或尺寸无效。")
                    decoded.append(source.convert("RGB"))
            with self.lock, self.torch.inference_mode():
                values = self.model.encode_document(decoded, batch_size=1, show_progress_bar=False)
            return [validate_multivector(value.detach().cpu().float().numpy()) for value in values]
        except ValueError:
            raise
        except Exception as exc:
            raise VisualModelError("文档视觉模型无法编码页面。") from exc

    def encode_query(self, query: str) -> np.ndarray:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("多向量检索需要输入文字问题。")
        try:
            tokenizer = self.model[0].tokenizer
            token_count = len(tokenizer(query, truncation=False, add_special_tokens=True)["input_ids"])
            if token_count > 512:
                raise ValueError("问题超过 512 个模型 token，请缩短后重试。")
            with self.lock, self.torch.inference_mode():
                vector = self.model.encode_query([query], batch_size=1, show_progress_bar=False)[0]
            return validate_multivector(vector.detach().cpu().float().numpy(), maximum=1024)
        except ValueError:
            raise
        except Exception as exc:
            raise VisualModelError("文档视觉模型无法编码问题。") from exc

    def maxsim(self, query: np.ndarray, vectors: list[np.ndarray]) -> list[float]:
        query = validate_multivector(query, maximum=1024)
        if not vectors:
            return []
        result = []
        with self.lock, self.torch.inference_mode():
            q = self.torch.as_tensor(query, dtype=self.torch.float32, device=self.device)
            for offset in range(0, len(vectors), 8):
                batch = [
                    self.torch.as_tensor(
                        validate_multivector(item), dtype=self.torch.float32, device=self.device
                    )
                    for item in vectors[offset : offset + 8]
                ]
                lengths = self.torch.tensor([len(item) for item in batch], device=self.device)
                padded = self.torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
                mask = self.torch.arange(padded.shape[1], device=self.device).unsqueeze(
                    0
                ) < lengths.unsqueeze(1)
                scores = self.torch.einsum("qd,bpd->bqp", q, padded)
                scores.masked_fill_(~mask.unsqueeze(1), -self.torch.inf)
                result.extend(scores.max(dim=-1).values.sum(dim=-1).cpu().tolist())
        if not all(np.isfinite(item) for item in result):
            raise VisualModelError("文档多向量排序分数无效。")
        return result
