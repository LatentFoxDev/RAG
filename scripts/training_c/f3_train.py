"""单机三进程同步数据并行。各卡累积本地梯度，每次更新只做一次梯度求和。"""

import hashlib
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from batch16 import SEED, epoch
from f3_plan import partition, rate, weight
from f_check import dataset
from f_step import paired, shuffled_sizes
from f_train import accumulate
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from train16 import DEVICE, LR, log, memory, old, setup

ROOT = Path("training_f3")
OUT = ROOT / "F"
SOURCE = Path("training_f/F")
START = 300
SHA = "5d922841c04772eda0bf39e65a622e0a5817e8edc4e39e8267f2bf76292fcb45"


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def restore(model, opt, start, rank):
    src = (SOURCE if start == START else OUT) / f"step-{start:04d}"
    path = src / "adapter_model.safetensors"
    if start == START and digest(path) != SHA:
        raise ValueError("第 300 步权重指纹不符")
    values = load_file(path, device="cpu")
    set_peft_model_state_dict(model, values)
    actual = get_peft_model_state_dict(model, save_embedding_layers=False)
    if actual.keys() != values.keys() or any(not torch.equal(v.cpu(), values[k]) for k, v in actual.items()):
        raise ValueError("LoRA 权重回读不一致")
    if start == START:
        torch.manual_seed(SEED + start * 3 + rank)
    else:
        state = torch.load(src / "resume.pt", weights_only=True, map_location="cpu")
        if state["step"] != start or state["hash"] != digest(path):
            raise ValueError("恢复快照不完整")
        opt.load_state_dict(state["opt"])
        cpu, gpu = state["rng"][rank]
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)


def save(model, opt, step, rank):
    # 全部进程校验完全一致后，由 0 号进程原子发布训练状态。
    current = torch.cat([p.detach().flatten() for p in model.parameters() if p.requires_grad])
    expected = current.clone()
    dist.broadcast(expected, src=0)
    if not torch.equal(current, expected):
        raise RuntimeError("三卡 LoRA 参数不一致")
    rng = [None] * 3
    dist.all_gather_object(rng, (torch.get_rng_state(), torch.cuda.get_rng_state()))
    if rank == 0:
        name = f"step-{step:04d}"
        tmp = OUT / ("." + name + "-" + str(os.getpid()))
        old.save_adapter(model, tmp)
        state = dict(step=step, hash=digest(tmp / "adapter_model.safetensors"), opt=opt.state_dict(), rng=rng)
        torch.save(state, tmp / "resume.pt")
        if torch.load(tmp / "resume.pt", map_location="cpu", weights_only=True)["step"] != step:
            raise RuntimeError("优化器快照读取失败")
        tmp.rename(OUT / name)
        log(saved=step)
    dist.barrier()


def synchronize(params, local, total):
    # accumulate() 返回本地均值梯度，按样本占比加权后求和，避免对三卡再取平均。
    if any(p.grad is None or p.grad.dtype != torch.float32 for p in params):
        raise RuntimeError("缺少梯度或精度不符")
    flat = torch.cat([p.grad.flatten() for p in params])
    flat.mul_(weight(local, total))
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    for p, g in zip(params, flat.split([p.numel() for p in params]), strict=True):
        p.grad.copy_(g.view_as(p))
    return torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()


def run(rank):
    ds = dataset()
    plan = epoch(ds.sizes)
    audit = shuffled_sizes()
    config = json.loads((SOURCE / "training-config.json").read_bytes())
    limits = config["microbatch_caps"].copy()
    if (
        len(plan) != 492
        or plan != json.loads((SOURCE / "order.json").read_bytes())
        or set(audit) != {k for k in ds.sizes if paired(ds, k)}
        or config["effective_batch"] != 16
        or config["lr"] != LR
    ):
        raise ValueError("原训练计划不一致")
    start = int(os.environ.get("RESUME_STEP", START))
    if not START <= start <= len(plan):
        raise ValueError(start)
    model, params, opt = setup()
    restore(model, opt, start, rank)
    seen = sum(map(len, plan[:start]))
    n_pairs = sum(k in audit for ids in plan[:start] for k in ids)
    if rank == 0:
        if start == START:
            OUT.mkdir()
            config.update(
                world_size=3,
                resume_step=START,
                optimizer_reset=True,
                source_weights=SHA,
                last_logged_step_before_interrupt=305,
                previous_run=str(SOURCE),
                schedule="original",
                backend="nccl",
            )
            old.dump(OUT / "training-config.json", config)
            old.dump(OUT / "order.json", plan)
        log(restored=start, seen=seen, pairs=n_pairs)
    dist.barrier()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for step in range(start + 1, len(plan) + 1):
            begin = time.monotonic()
            keys = plan[step - 1]
            parts = partition(keys, ds.sizes, audit)
            local = parts[rank]
            torch.cuda.reset_peak_memory_stats()
            values, micros = accumulate(ds, local, limits, model, opt, pool)
            if sum(micros) != len(local) or not all(map(math.isfinite, values)):
                raise RuntimeError((step, rank, values))
            norm = synchronize(params, len(local), len(keys))
            lr = rate(step, len(plan), LR)
            opt.param_groups[0]["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            reports = [None] * 3
            dist.all_gather_object(
                reports, dict(n=len(local), micros=micros, values=values, norm=norm, **memory())
            )
            seen += len(keys)
            count = sum(k in audit for k in keys)
            n_pairs += count
            if rank == 0:
                sums = [sum(r["values"][i] for r in reports) for i in range(4)]
                if sum(r["n"] for r in reports) != len(keys) or any(
                    abs(r["norm"] - norm) > 1e-5 for r in reports
                ):
                    raise RuntimeError("三卡梯度或样本数不一致")
                record = dict(
                    step=step,
                    total=len(plan),
                    seen=seen,
                    paired_seen=n_pairs,
                    views=seen + n_pairs,
                    pairs=count,
                    lr=lr,
                    loss=sums[0] / len(keys),
                    sft=sums[1] / len(keys),
                    answer_kl=sums[2] / count if count else None,
                    citation_kl=sums[3] / count if count else None,
                    grad_norm=norm,
                    seconds=round(time.monotonic() - begin, 2),
                    batch=[r["n"] for r in reports],
                    peak_gib=[r["peak_gib"] for r in reports],
                    reserved_gib=[r["reserved_gib"] for r in reports],
                )
                with (OUT / f"steps-from-{start}.jsonl").open("a") as out:
                    print(json.dumps(record), file=out, flush=True)
                log(**record)
            if step == start + 1 or step % 20 == 0 or step == len(plan):
                save(model, opt, step, rank)
    if (seen, n_pairs) != (7864, 2620):
        raise RuntimeError((seen, n_pairs))
    if rank == 0:
        old.save_adapter(model, OUT / "epoch-1")
        old.dump(
            OUT / "done.json", dict(steps=len(plan), seen=seen, paired_seen=n_pairs, optimizer_reset_at=300)
        )
    dist.barrier()


if __name__ == "__main__":
    # 由启动器为每个进程单独映射一张物理卡，兼容原来的 cuda:0 设备配置。
    if torch.cuda.device_count() != 1 or int(os.environ["WORLD_SIZE"]) != 3:
        raise RuntimeError("每个进程应只看到一张卡")
    torch.cuda.set_device(DEVICE)
    torch.cuda.set_per_process_memory_fraction(0.935)
    dist.init_process_group("nccl")
    try:
        run(dist.get_rank())
    finally:
        dist.destroy_process_group()
