"""Versioned overlapping token windows for the optional local embedding service.

This representation is deliberately separate from the original model ID.
Input and chunk boundaries use fast-tokenizer Unicode character offsets.
"""

from __future__ import annotations

import math

LONG_MODEL_ID = "paraphrase-multilingual-MiniLM-L12-v2@e8f8c211-window126-stride110-mean-v1"
WINDOW_TOKENS = 126
OVERLAP_TOKENS = 16
MAX_WINDOWS_PER_TEXT = 64
MAX_WINDOWS_PER_BATCH = 1024
INFERENCE_MICROBATCH = 16


class WindowLimitError(ValueError):
    """A request cannot be encoded safely within the declared limits."""


class EmbeddingOutputError(ValueError):
    """The encoder produced unusable window vectors."""


def _offsets(tokenizer, text):
    result = tokenizer(text, add_special_tokens=False, truncation=False, return_offsets_mapping=True)
    offsets = result.get("offset_mapping")
    if not isinstance(offsets, (list, tuple)):
        raise WindowLimitError("模型 tokenizer 不支持准确字符位置")
    previous_start = previous_end = 0
    for item in offsets:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            raise WindowLimitError("模型 tokenizer 返回了无效字符位置")
        start, end = item
        if (
            type(start) is not int
            or type(end) is not int
            or start < previous_start
            or end < previous_end
            or end <= start
            or end > len(text)
        ):
            raise WindowLimitError("模型 tokenizer 返回了无效字符位置")
        previous_start, previous_end = start, end
    return offsets


def make_windows(text, tokenizer):
    """Return (original substring, original-token weight), with coverage and overlap.

    Re-tokenize each substring: subword splits at window boundaries may change
    the token count. Reduce its end rather than silently truncating a window.
    """
    offsets = _offsets(tokenizer, text)
    count = len(offsets)
    if count == 0:
        raise WindowLimitError("文本不能生成有效 token")
    if count <= WINDOW_TOKENS:
        return [(text, count)]
    if count > WINDOW_TOKENS + (MAX_WINDOWS_PER_TEXT - 1) * (WINDOW_TOKENS - OVERLAP_TOKENS):
        raise WindowLimitError("单条文本超过 64 个 token 窗口上限")
    windows = []
    first = 0
    while first < count:
        end = min(first + WINDOW_TOKENS, count)
        while end > first:
            char_start = 0 if first == 0 else offsets[first][0]
            char_end = len(text) if end == count else offsets[end - 1][1]
            window = text[char_start:char_end]
            actual = len(_offsets(tokenizer, window))
            if 0 < actual <= WINDOW_TOKENS:
                break
            end -= 1
        if end <= first or not window:
            raise WindowLimitError("无法在模型窗口限制内切分文本")
        windows.append((window, end - first))
        if len(windows) > MAX_WINDOWS_PER_TEXT:
            raise WindowLimitError("单条文本超过 64 个 token 窗口上限")
        if end == count:
            break
        following = end - OVERLAP_TOKENS
        if following <= first:
            raise WindowLimitError("窗口重叠导致分段无法前进")
        first = following
    return windows


def encode_long_texts(encoder, texts):
    """Encode bounded windows in microbatches, then mean-pool per input and normalize."""
    tokenizer = getattr(encoder, "tokenizer", None)
    if tokenizer is None or not getattr(tokenizer, "is_fast", False):
        raise WindowLimitError("长文本模式需要支持字符位置的 fast tokenizer")
    groups = [make_windows(text, tokenizer) for text in texts]
    if sum(map(len, groups)) > MAX_WINDOWS_PER_BATCH:
        raise WindowLimitError("单批文本超过 1024 个 token 窗口上限，请缩小批量")
    flat = [window for group in groups for window, _ in group]
    if all(len(group) == 1 for group in groups):
        # Same batch and same model call as the original path for short inputs.
        encoded = encoder.encode(flat, normalize_embeddings=True, show_progress_bar=False)
    else:
        encoded = []
        for start in range(0, len(flat), INFERENCE_MICROBATCH):
            encoded.extend(
                encoder.encode(
                    flat[start : start + INFERENCE_MICROBATCH],
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
            )
    if len(encoded) != len(flat):
        raise EmbeddingOutputError("模型返回的窗口数量不匹配")
    result = []
    position = 0
    for group in groups:
        if len(group) == 1:
            vector = list(map(float, encoded[position]))
            position += 1
            if not vector or not all(math.isfinite(v) for v in vector) or math.hypot(*vector) == 0:
                raise EmbeddingOutputError("模型返回空向量、零向量或无效数值")
            result.append(vector)
            continue
        summed = None
        for _, weight in group:
            vector = list(map(float, encoded[position]))
            position += 1
            if not vector or not all(math.isfinite(v) for v in vector) or math.hypot(*vector) == 0:
                raise EmbeddingOutputError("模型返回空向量、零向量或无效数值")
            if summed is None:
                summed = [0.0] * len(vector)
            if len(vector) != len(summed):
                raise EmbeddingOutputError("窗口向量维度不一致")
            for i, value in enumerate(vector):
                summed[i] += weight * value
        norm = math.hypot(*summed)
        if not math.isfinite(norm) or norm == 0:
            raise EmbeddingOutputError("窗口聚合结果为空或非有限值")
        result.append([value / norm for value in summed])
    return result
