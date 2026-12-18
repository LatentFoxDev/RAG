"""在完整三卡检查点切换训练进程，只向指定的旧启动器发送退出信号。"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch


def main():
    root = Path("training_f3")
    target, launcher = map(int, sys.argv[1:])
    child = Path(f"/proc/{launcher}")
    fixed = os.environ.get("FIXED_FROM")
    if fixed and int(fixed) != target:
        raise ValueError("固定批量的切换步不匹配")
    parent = int((root / ("dense/job.pid" if fixed else "job.pid")).read_text())
    trainer = b"training_f3/dense_train.py" if fixed else b"training_f3/f3_train.py"
    steps = root / ("dense/steps-from-340.jsonl" if fixed else "F/steps-from-300.jsonl")
    wrapper = root / ("run24.sh" if fixed else "run_dense.sh")
    expected = root / f"F/step-{target:04d}"

    def verify():
        if not (root / "stage").read_text().strip() == "train":
            raise RuntimeError("原训练状态异常")
        if int((child / "stat").read_text().split()[3]) != parent:
            raise RuntimeError("原进程树变化")
        cmd = (child / "cmdline").read_bytes()
        if b"torch.distributed.run" not in cmd or trainer not in cmd:
            raise RuntimeError("原训练器身份不匹配")
        if (child / "cwd").resolve() != Path.cwd().resolve():
            raise RuntimeError("项目目录不匹配")
        return json.loads(steps.read_text().splitlines()[-1])["step"]

    verify()
    subprocess.run(["bash", "-n", str(wrapper)], check=True)
    for name in ["frozen", "dense"] + (["batch24"] if fixed else []):
        subprocess.run(["sha256sum", "-c", str(root / (name + ".sha256"))], check=True)
    print("waiting", target, flush=True)
    deadline = time.monotonic() + 900
    while not expected.is_dir():
        if time.monotonic() > deadline or not child.exists():
            raise RuntimeError("等待检查点超时")
        time.sleep(0.5)
    state = torch.load(expected / "resume.pt", map_location="cpu", weights_only=True)
    with (expected / "adapter_model.safetensors").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != state["hash"]:
            raise ValueError("权重指纹错误")
    if (
        state["step"] != target
        or len(state["rng"]) != 3
        or len(state["opt"]["state"]) != 372
        or any(
            int(s["step"]) != target - 300
            or not torch.isfinite(s["exp_avg"]).all()
            or not torch.isfinite(s["exp_avg_sq"]).all()
            for s in state["opt"]["state"].values()
        )
    ):
        raise RuntimeError("优化器状态异常")
    if verify() != target:
        raise RuntimeError("超出切换边界，保留原进程")
    print("verified", target, flush=True)
    os.kill(launcher, signal.SIGTERM)
    for _ in range(120):
        proc = Path(f"/proc/{parent}/stat")
        if not child.exists() and (not proc.exists() or proc.read_text().split()[2] == "Z"):
            break
        time.sleep(0.5)
    if child.exists():
        raise RuntimeError("旧任务尚未退出")
    os.environ["SWITCH"] = "340" if fixed else str(target)
    os.environ["BEGIN"] = str(target)
    (root / ("batch24/job.pid" if fixed else "dense/job.pid")).write_text(str(os.getpid()))
    os.execlp("bash", "bash", str(wrapper))


if __name__ == "__main__":
    main()
