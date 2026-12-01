"""Safely configure a loopback text-reranker tunnel while preserving the existing .env."""

from __future__ import annotations

import argparse
import os
import re
import uuid
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("RESEARCH_CROSS_ENCODER_URL", "RESEARCH_CROSS_ENCODER_TOKEN")


def configure(env_path: Path, token_path: Path, url: str) -> Path:
    parsed = urlparse(url)
    if (
        parsed.scheme != "http"
        or parsed.hostname not in ("127.0.0.1", "localhost")
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or parsed.path not in ("", "/")
    ):
        raise ValueError("文字重排地址必须是无凭据的本机 HTTP 隧道")
    token = token_path.read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{16,}", token):
        raise ValueError("令牌文件格式无效，停止配置")
    original = env_path.read_bytes()
    text = original.decode("utf-8")
    newline = "\r\n" if "\r\n" in text else "\n"
    values = {KEYS[0]: url.rstrip("/"), KEYS[1]: token}
    lines = text.splitlines(keepends=True)
    seen = set()
    for index, line in enumerate(lines):
        match = re.match(
            r"^\s*(?:export\s+)?(RESEARCH_CROSS_ENCODER_URL|RESEARCH_CROSS_ENCODER_TOKEN)\s*=", line
        )
        if match:
            key = match.group(1)
            if key in seen:
                raise ValueError("配置项重复，已停止以避免改变错误条目")
            seen.add(key)
            suffix = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
            lines[index] = f"{key}={values[key]}{suffix}"
    if lines and not lines[-1].endswith(("\r", "\n")):
        lines[-1] += newline
    lines.extend(f"{key}={values[key]}{newline}" for key in KEYS if key not in seen)
    suffix = uuid.uuid4().hex
    backup = env_path.with_name(f".env.backup-before-text-rerank-{suffix}")
    temporary = env_path.with_name(f".env-text-rerank-{suffix}.tmp")
    with backup.open("xb") as stream:
        stream.write(original)
    with temporary.open("xb") as stream:
        stream.write("".join(lines).encode("utf-8"))
    os.replace(temporary, env_path)
    return backup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--url", required=True)
    args = parser.parse_args()
    backup = configure(args.env_file, args.token_file, args.url)
    print(f"文字重排隧道已配置；原配置备份：{backup}")


if __name__ == "__main__":
    main()
