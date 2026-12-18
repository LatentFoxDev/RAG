"""本机原生推理服务的离线证据格式对照。"""

import asyncio
import base64
import json

import httpx
from pydantic import ValidationError

from research_agent.llm import ModelError, ModelTransportError, pdf_page_prompt
from research_agent.schemas import VisualAnswerOutput, VisualAnswerReviewOutput
from scripts.local_vlm_evidence_format import EVIDENCE_FIRST, named_visual_source, study_prompt
from scripts.local_vlm_passages import PASSAGE_ID, expand_answer, make_input, passage_prompt


class StudyClient:
    def __init__(self, settings, profile, transport=None):
        self.settings = settings
        self.profile = profile
        self.transport = transport
        if not settings.local_answer_base_url or settings.model_base_url != settings.local_answer_base_url:
            raise ValueError("离线推理需要明确指定同一个本机服务地址")

    async def structured(
        self, task, payload, schema, *, images, on_usage, max_output_tokens=None, on_wire=None
    ):
        settings = self.settings
        answer = schema is VisualAnswerOutput
        spec = schema
        if self.profile == PASSAGE_ID:
            data, bindings = make_input(payload, [sid for sid, _ in images])
            system, user, spec = passage_prompt(data, review=not answer)
        else:
            system, user = study_prompt(task, payload, schema, profile=self.profile)
        parts = []
        if self.profile == EVIDENCE_FIRST and schema in (VisualAnswerOutput, VisualAnswerReviewOutput):
            primary = named_visual_source(
                payload["question"], payload["sources"], {sid for sid, _ in images}, allow_flat_caption=True
            )
            if primary:
                images = sorted(images, key=lambda pair: pair[0] != primary)
        if len(images) > 4 or sum(len(raw) for _, raw in images) > 12 * 1024**2:
            raise ModelError("离线图片数量或体积超限")
        cropped = {s["source_id"] for s in payload["sources"] if s.get("visual_crop")}
        for sid, raw in images:
            if len(raw) > 4 * 1024**2 or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ModelError("原生评测只接受已校验的 PDF 渲染 PNG")
            label = pdf_page_prompt(sid, crop=sid in cropped)
            if self.profile == PASSAGE_ID:
                label += f" 原页图编号 {sid}.I。"
            parts.append({"type": "text", "text": label})
            uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
            parts.append({"type": "image_url", "image_url": {"url": uri, "detail": "high"}})
        text = {"type": "text", "text": user}
        content = parts + [text] if settings.local_answer_image_position == "first" else [text] + parts
        body = {
            "model": settings.local_answer_model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content if parts else user},
            ],
            "max_tokens": min(settings.model_max_tokens, max_output_tokens or settings.model_max_tokens),
            "temperature": 0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object", "schema": spec.model_json_schema()},
        }
        endpoint = settings.local_answer_base_url.rstrip("/") + "/chat/completions"
        async with httpx.AsyncClient(
            transport=self.transport, trust_env=False, follow_redirects=False, timeout=settings.model_timeout
        ) as client:
            for attempt in range(2):
                try:
                    async with asyncio.timeout(settings.model_timeout):
                        async with client.stream("POST", endpoint, json=body) as response:
                            if response.status_code in (429, 500, 502, 503, 504):
                                raise ModelTransportError(f"本机推理服务返回 {response.status_code}")
                            if response.status_code != 200:
                                raise ModelError(f"本机推理请求返回 {response.status_code}")
                            raw_json = bytearray()
                            async for chunk in response.aiter_bytes():
                                raw_json.extend(chunk)
                                if len(raw_json) > 2_000_000:
                                    raise ModelError("本机模型响应过大")
                    result = json.loads(raw_json)
                    choice = result["choices"][0]
                    content = choice["message"]["content"]
                    if not isinstance(content, str):
                        raise ValueError("回复缺少 JSON 文本")
                    if on_wire:
                        on_wire(content)
                    if choice.get("finish_reason") == "length":
                        raise ValueError("输出被截断")
                    value = spec.model_validate_json(content)
                    tokens = result.get("usage", {}).get("total_tokens", 0)
                    if type(tokens) is int and tokens >= 0:
                        on_usage(tokens)
                    return (
                        expand_answer(value, payload["sources"], bindings)
                        if self.profile == PASSAGE_ID and answer
                        else value
                    )
                except (httpx.TransportError, TimeoutError, ModelTransportError) as error:
                    if attempt:
                        raise ModelTransportError("本机推理中断") from error
                    await asyncio.sleep(0.5)
                except (ValueError, KeyError, TypeError, IndexError, ValidationError) as error:
                    raise ModelError("模型输出或证据引用校验失败") from error
