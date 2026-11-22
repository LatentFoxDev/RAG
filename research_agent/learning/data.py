"""JSONL labels and query-group splits; never derive labels from the answer model."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

from research_agent.retrieval import normalize_text

SPLITS = ("train", "val", "test")
MAX_DATA_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class Example:
    query: str
    text: str
    label: float
    id: str
    title: str = ""
    query_id: str = ""
    group_id: str = ""
    split: str = ""
    metadata: dict | None = None

    def chunk(self) -> dict:
        return {
            "id": self.id,
            "document_id": self.id,
            "title": self.title,
            "text": self.text,
            "locator": "训练候选（非研究证据）",
        }


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def dataset_digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        payload = stream.read(MAX_DATA_BYTES + 1)
    if len(payload) > MAX_DATA_BYTES:
        raise ValueError("训练数据超过 32 MiB，请先抽样")
    return hashlib.sha256(payload).hexdigest()


def _text(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} 必须是非空文本")
    if len(value) > 100_000:
        raise ValueError(f"{field} 超过 100000 字符限制")
    return value


def _candidate(record: dict, query: str, candidate, label, line: int) -> Example:
    if isinstance(candidate, str):
        candidate = {"text": candidate}
    if not isinstance(candidate, dict):
        raise ValueError("候选必须是文本或含 text 的对象")
    text = _text(candidate.get("text"), "text")
    title = candidate.get("title", "")
    if not isinstance(title, str):
        raise ValueError("title 必须是文本")
    if isinstance(label, bool) or not isinstance(label, (float, int)):
        raise ValueError("label 必须是 0 至 3 的数值")
    if not 0 <= label <= 3 or not math.isfinite(label):
        raise ValueError("label 必须是 0 至 3 的有限数值")
    query_id = record.get("query_id", "")
    if not isinstance(query_id, str):
        raise ValueError("query_id 必须是文本")
    split = record.get("split", "")
    if split not in ("", *SPLITS):
        raise ValueError("split 只允许 train、val、test")
    metadata = candidate.get("metadata", record.get("metadata", {}))
    if not isinstance(metadata, dict):
        raise ValueError("metadata 必须是 JSON 对象")
    row_id = candidate.get("id", "") or digest(normalize_text(query) + "\0" + title + "\0" + text)[:24]
    if not isinstance(row_id, str):
        raise ValueError("候选 id 必须是文本")
    return Example(query, text, float(label), row_id, title, query_id, "", split, metadata)


def load_examples(path: str | Path) -> list[Example]:
    with Path(path).open("rb") as stream:
        payload = stream.read(MAX_DATA_BYTES + 1)
    if len(payload) > MAX_DATA_BYTES:
        raise ValueError("训练数据超过 32 MiB，请先抽样")
    try:
        lines = payload.decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("训练数据必须使用 UTF-8 编码") from exc
    examples = []
    for number, raw in enumerate(lines, 1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict):
                raise ValueError("每行必须是 JSON 对象")
            query = _text(obj.get("query"), "query")
            if "positive" in obj or "negative" in obj:
                if "text" in obj or "label" in obj:
                    raise ValueError("不要混用 pairwise 与 pointwise 格式")
                if "positive" not in obj or "negative" not in obj:
                    raise ValueError("pairwise 行同时需要 positive 和 negative")
                examples.append(_candidate(obj, query, obj["positive"], 1, number))
                examples.append(_candidate(obj, query, obj["negative"], 0, number))
            else:
                examples.append(_candidate(obj, query, obj, obj.get("label"), number))
        except (ValueError, TypeError) as exc:
            raise ValueError(f"训练数据第 {number} 行：{exc}") from exc
    if not examples:
        raise ValueError("训练数据为空")
    # Union normalized query text AND explicit query_id. Different query IDs
    # cannot hide duplicate queries; the same query ID can group paraphrases.
    parents = {}

    def find(key: str) -> str:
        parents.setdefault(key, key)
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    for example in examples:
        query_key = "q:" + normalize_text(example.query)
        root = find(query_key)
        if example.query_id:
            other = find("id:" + example.query_id)
            parents[max(root, other)] = min(root, other)
    grouped = [replace(row, group_id=digest(find("q:" + normalize_text(row.query)))[:24]) for row in examples]
    seen = {}
    unique = []
    for row in grouped:
        key = (normalize_text(row.query), normalize_text(row.text), normalize_text(row.title))
        if key in seen:
            previous = seen[key]
            if row.label != previous.label or row.split != previous.split:
                raise ValueError("重复 query/text 的标签或 split 冲突，可能存在分组泄漏")
            continue
        seen[key] = row
        unique.append(row)
    for query_rows in query_groups(unique):
        if len(query_rows) > 200:
            raise ValueError("每个 query 最多 200 个标注候选，请先抽样")
        if len({row.id for row in query_rows}) != len(query_rows):
            raise ValueError("同一 query 下候选 id 重复")
        labels = {row.label for row in query_rows}
        if len(labels) < 2 or max(labels) <= 0:
            raise ValueError("每个 query 至少需要两个不同相关性等级的候选，并包含相关候选")
    return unique


def query_groups(rows: list[Example]) -> list[list[Example]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[normalize_text(row.query)].append(row)
    return [sorted(grouped[key], key=lambda row: row.id) for key in sorted(grouped)]


def split_examples(
    rows: list[Example],
    seed: int = 42,
    val_fraction: float = 0.2,
    test_fraction: float = 0.2,
) -> dict[str, list[Example]]:
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("验证/测试比例必须大于 0 且总和小于 1")
    groups = sorted({row.group_id for row in rows})
    if len(groups) < 3:
        raise ValueError("至少需要 3 个独立 query 组才能划分训练、验证、测试集")
    explicit = [bool(row.split) for row in rows]
    allocation = {}
    if any(explicit):
        if not all(explicit):
            raise ValueError("显式 split 必须在所有行填写，不能与自动划分混用")
        for row in rows:
            previous = allocation.setdefault(row.group_id, row.split)
            if previous != row.split:
                raise ValueError("query 分组泄漏：同一规范化问题或 query_id 出现在多个 split")
    else:
        random.Random(seed).shuffle(groups)
        n_val, n_test = max(1, round(len(groups) * val_fraction)), max(1, round(len(groups) * test_fraction))
        if n_val + n_test >= len(groups):
            raise ValueError("当前组数不足以按指定比例保留训练组")
        for index, group in enumerate(groups):
            allocation[group] = "val" if index < n_val else "test" if index < n_val + n_test else "train"
    result = {name: [] for name in SPLITS}
    for row in rows:
        result[allocation[row.group_id]].append(replace(row, split=allocation[row.group_id]))
    if any(not part for part in result.values()):
        raise ValueError("train、val、test 都必须包含独立 query 组")
    return result


def split_manifest(parts: dict[str, list[Example]]) -> dict:
    return {
        name: {
            "examples": len(rows),
            "queries": len(query_groups(rows)),
            "query_groups": sorted({row.group_id for row in rows}),
            "positive_examples": sum(row.label > 0 for row in rows),
        }
        for name, rows in parts.items()
    }


def overlap_warnings(parts: dict[str, list[Example]]) -> list[str]:
    text_sets = {name: {digest(normalize_text(row.text)) for row in rows} for name, rows in parts.items()}
    overlap = sum(len(text_sets[a] & text_sets[b]) for a, b in (("train", "val"), ("train", "test")))
    warnings = ["query 分组划分仅避免相同问题/同 query_id 跨集；不保证主题、时间或来源文档独立。"]
    if overlap:
        warnings.append(f"检测到训练集与验证/测试集之间 {overlap} 个交集文本计数；若评估文档泛化需另外分组。")
    if any((row.metadata or {}).get("toy") for rows in parts.values() for row in rows):
        warnings.append("包含 toy 教学数据：指标只验证训练流程，不能代表真实检索效果。")
    return warnings
