"""载入离线候选 GGUF 与视觉投影，在回环接口完成真实页图问答与引用校验。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def fingerprint(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("checkpoint", "vision", "server", "data", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--lora", type=Path)
    parser.add_argument("--cited-review", action="store_true")
    parser.add_argument("--polar-review-form", choices=("bare", "explicit"), default="bare")
    parser.add_argument("--without-labels", action="store_true")
    parser.add_argument("--prompt-profile", choices=("concise", "passage-id-v1"), default="passage-id-v1")
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error("请使用本机非特权端口")
    for k in ("checkpoint", "vision", "server", "data"):
        setattr(args, k, getattr(args, k).resolve(strict=True))
    if args.lora:
        args.lora = args.lora.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=False)
    q = hashlib.sha256()
    meta = {
        "checkpoint_sha256": fingerprint(args.checkpoint),
        "vision_sha256": fingerprint(args.vision),
        "server_sha256": fingerprint(args.server),
        "backend": args.backend,
        "image_tokens": 768,
        "cited_review": args.cited_review,
        "prompt_profile": args.prompt_profile,
    }
    if args.lora:
        meta["lora_sha256"] = fingerprint(args.lora)
    if args.polar_review_form == "explicit":
        meta["polar_review_form"] = "explicit"
    q.update(json.dumps(meta, sort_keys=True).encode())
    base_url = f"http://127.0.0.1:{args.port}"
    checkpoint_name = args.lora.stem if args.lora else args.checkpoint.parent.name
    alias = "offline-" + checkpoint_name
    cmd = [
        str(args.server),
        "--model",
        str(args.checkpoint),
        "--mmproj",
        str(args.vision),
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--alias",
        alias,
        "--parallel",
        "1",
        "--ctx-size",
        "16384",
        "--image-max-tokens",
        "768",
        "--cache-ram",
        "0",
        "--threads",
        "6",
        "--n-gpu-layers",
        "0" if args.backend == "cpu" else "99",
    ]
    if args.backend == "cuda":
        cmd += ["--device", "CUDA0"]
    if args.lora:
        cmd += ["--lora", str(args.lora)]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
    fetch = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        fetch.open(base_url + "/health", timeout=0.3).close()
    except OSError:
        pass
    else:
        raise ValueError("评测端口已有服务")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    with (args.out / "native.log").open("xb") as log:
        owned = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=flags)
        try:
            for _ in range(120):
                if owned.poll() is not None:
                    raise RuntimeError("本机候选服务未成功加载")
                try:
                    with fetch.open(base_url + "/health", timeout=1) as resp:
                        if json.load(resp).get("status") == "ok":
                            break
                except (OSError, ValueError):
                    time.sleep(0.5)
            else:
                raise TimeoutError("本机权重加载超时")
            run = [
                sys.executable,
                "-X",
                "utf8",
                "-m",
                "scripts.train_local_vlm",
                "eval",
                "--device",
                "cpu",
                "--base",
                str(args.checkpoint.parent),
                "--data",
                str(args.data),
                "--out",
                str(args.out / "eval"),
                "--server-url",
                base_url + "/v1",
                "--server-model",
                alias,
                "--server-identity",
                q.hexdigest(),
                "--resume-eval",
                "--max-new-tokens",
                "1024",
                "--prompt-profile",
                args.prompt_profile,
                "--image-position",
                "first",
                "--post-review",
            ]
            if args.cited_review:
                run.append("--cited-review")
            if args.without_labels:
                if args.cited_review:
                    raise ValueError("无标签快照使用与工作台相同的原始复核输入")
                run = [
                    sys.executable, "-X", "utf8", "-m", "scripts.predict_local_vlm_stored_packets",
                    "--data", str(args.data), "--out", str(args.out / "eval"),
                    "--server-url", base_url + "/v1", "--server-model", alias,
                    "--server-identity", q.hexdigest(), "--checkpoint", checkpoint_name,
                    "--prompt-profile", args.prompt_profile,
                ]
            if args.polar_review_form == "explicit":
                run.extend(["--polar-review-form", "explicit"])
            with (args.out / "evaluation.log").open("xb") as elog:
                subprocess.run(
                    run, stdout=elog, stderr=subprocess.STDOUT, env=env, check=True, creationflags=flags
                )
            meta["data_sha256"] = fingerprint(args.data)
            meta["predictions_sha256"] = fingerprint(args.out / "eval/predictions.jsonl")
            (args.out / "receipt.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(json.dumps(meta))
        finally:
            owned.terminate()
            try:
                owned.wait(timeout=10)
            except subprocess.TimeoutExpired:
                owned.kill()
                owned.wait()


if __name__ == "__main__":
    main()
