"""Package only source files needed by the remote text reranker; no data or credentials."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILES = (
    "research_agent/__init__.py",
    "research_agent/neural_ranker.py",
    "research_agent/retrieval.py",
    "research_agent/reranker_service.py",
    "research_agent/text_reranker_service.py",
    "research_agent/learning/__init__.py",
    "research_agent/learning/model.py",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tarfile.open(args.output, "x:gz") as archive:
        for relative in FILES:
            source = ROOT / relative
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"源码缺失或是软链接：{relative}")
            archive.add(source, arcname=relative, recursive=False)
    print(
        f"files={len(FILES)} bytes={args.output.stat().st_size} sha256={hashlib.sha256(args.output.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
