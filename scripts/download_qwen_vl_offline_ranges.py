"""Resume pinned Qwen shards on a node whose DNS needs explicit host mappings."""

from __future__ import annotations

import argparse
import ipaddress
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

if __package__:
    from .prepare_qwen_vl_reranker import download_ranges
    from .verify_qwen_vl_offline import WEIGHTS
else:
    from prepare_qwen_vl_reranker import download_ranges
    from verify_qwen_vl_offline import WEIGHTS


def main():
    parser = argparse.ArgumentParser(description="按固定哈希清单在服务器分段续传 Qwen3-VL 8B")
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument(
        "--resolve", action="append", default=[], help="临时 DNS 映射，例如 example.com:443:1.2.3.4"
    )
    parser.add_argument("--only", action="append", choices=list(WEIGHTS), default=[])
    args = parser.parse_args()
    endpoint = urlparse(args.endpoint)
    if (
        endpoint.scheme != "https"
        or not endpoint.hostname
        or endpoint.username
        or endpoint.password
        or (endpoint.query or endpoint.fragment or endpoint.path not in ("", "/"))
    ):
        raise SystemExit("下载地址必须是无凭据的 HTTPS 站点地址。")
    for item in args.resolve:
        host, separator, address = item.rpartition(":443:")
        if not separator or not re.fullmatch(r"[A-Za-z0-9.-]+", host):
            raise SystemExit("临时 DNS 映射格式无效。")
        ipaddress.ip_address(address)
    directory = args.model_dir.resolve(strict=True)
    names = args.only or list(WEIGHTS)
    entries = [SimpleNamespace(rfilename=name, size=WEIGHTS[name][0]) for name in names]
    with ThreadPoolExecutor(max_workers=min(4, len(entries))) as pool:
        list(
            pool.map(
                lambda entry: download_ranges(
                    directory, entry, args.endpoint.rstrip("/"), resolve=args.resolve
                ),
                entries,
            )
        )
    print("分段下载已完成；请运行 verify_qwen_vl_offline.py 校验完整权重。", flush=True)


if __name__ == "__main__":
    main()
