from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RESEARCH_", env_file=ROOT / ".env", extra="ignore", env_file_encoding="utf-8"
    )
    data_dir: Path = ROOT / "data"
    model_base_url: str = "https://api.deepseek.com/v1"
    model_name: str = ""
    visual_answer_model_name: str = "deepseek-flash"
    local_answer_base_url: str = ""
    local_answer_share_gpu: bool = False
    local_answer_model_name: str = Field(default="", max_length=160)
    local_answer_profile: Literal["standard", "compact", "focused", "concise", "qwen2b"] = "standard"
    local_answer_image_position: Literal["last", "first"] = "last"
    model_api_key: SecretStr = SecretStr("")
    model_allow_no_key: bool = False
    model_json_mode: bool = True
    model_deepseek_thinking: Literal["default", "enabled", "disabled"] = "default"
    model_timeout: float = Field(default=90, ge=1, le=300)
    model_max_tokens: int = Field(default=6000, ge=256, le=32000)
    api_token: SecretStr = SecretStr("")
    search_api_key: SecretStr = SecretStr("")
    ranker_path: str = ""
    embedding_base_url: str = ""
    embedding_model: str = ""
    embedding_api_key: SecretStr = SecretStr("")
    visual_model_dir: str = ""
    visual_device: Literal["auto", "cpu", "cuda"] = "auto"
    image_visual_device: Literal["inherit", "auto", "cpu", "cuda"] = "inherit"
    colsmol_adapter_dir: str = ""
    colsmol_base_dir: str = ""
    multimodal_reranker_path: str = ""
    multimodal_reranker_url: str = ""
    multimodal_reranker_token: SecretStr = SecretStr("")
    multimodal_reranker_device: str = "cuda"
    multimodal_reranker_quantization: Literal["none", "nf4"] = "none"
    multimodal_reranker_candidates: int = Field(default=20, ge=1, le=100)
    multimodal_reranker_batch_size: int = Field(default=1, ge=1, le=4)
    frontend_dir: Path = ROOT / "frontend" / "dist"

    @property
    def model_configured(self) -> bool:
        return bool(self.model_name and (self.model_api_key.get_secret_value() or self.model_allow_no_key))

    @field_validator("local_answer_base_url")
    @classmethod
    def local_answer_url(cls, value):
        if not value:
            return value
        value = cls.endpoint_without_credentials(value)
        parsed = urlparse(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in ("127.0.0.1", "::1")
            or parsed.path != "/v1"
            or not parsed.port
        ):
            raise ValueError("本地回答地址须为 http://127.0.0.1:端口/v1 或 IPv6 回环地址。")
        return value

    @model_validator(mode="after")
    def local_answer_settings(self):
        if bool(self.local_answer_base_url) != bool(self.local_answer_model_name.strip()):
            raise ValueError("本地回答模型名称和回环地址须同时配置。")
        return self

    @field_validator("model_base_url", "embedding_base_url")
    @classmethod
    def endpoint_without_credentials(cls, value):
        if not value:
            return value
        parsed = urlparse(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("模型地址必须为不包含密钥或查询参数的 HTTP(S) 地址")
        return value.rstrip("/")

    @field_validator(
        "ranker_path",
        "visual_model_dir",
        "colsmol_adapter_dir",
        "colsmol_base_dir",
        "multimodal_reranker_path",
    )
    @classmethod
    def resolve_ranker(cls, value):
        if not value:
            return value
        path = Path(value)
        return str(path if path.is_absolute() else ROOT / path)

    @field_validator("multimodal_reranker_device")
    @classmethod
    def reranker_device_valid(cls, value):
        import re

        if not re.fullmatch(r"cpu|cuda(?::\d{1,2})?", value):
            raise ValueError("多模态重排设备只支持 cpu、cuda 或 cuda:N")
        return value

    @field_validator("multimodal_reranker_url")
    @classmethod
    def reranker_url_valid(cls, value):
        if not value:
            return value
        parsed = urlparse(value)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in ("127.0.0.1", "localhost")
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
        ):
            raise ValueError("远程重排地址须为本机 HTTP 地址；远程服务器请通过 SSH 隧道连接。")
        return value.rstrip("/")
