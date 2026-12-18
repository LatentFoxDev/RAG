"""保留原始 PDF、已完成的检索和字符位置，只修正无法写入 UTF-8 的代理码元。"""
import argparse
import json
import re
from pathlib import Path

import retrieve

original = retrieve.parse_document
surrogate = re.compile(r"[\ud800-\udfff]")


def clean(value):
    if isinstance(value, str):
        return surrogate.sub("\ufffd", value)
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    return value


def parse(name, raw):
    doc = original(name, raw)
    offsets = [m.start() for m in surrogate.finditer(doc.content)]
    if offsets:
        print(json.dumps({"file": name, "replaced_surrogates": len(offsets), "first": offsets[0]}), flush=True)
    doc.content = clean(doc.content)
    doc.pdf_pages = clean(doc.pdf_pages)
    doc.metadata = clean(doc.metadata)
    return doc


if __name__ == "__main__":
    retrieve.parse_document = parse
    retrieve.main(argparse.Namespace(
        work=Path(".."),
        reranker="/aiarena/gpfs/ResearchAgent-Qwen2B-SPIQA-20261104-v1/models/Qwen3-VL-Reranker-2B-4bd860ac",
        rerank_device="cuda:0",
    ))
