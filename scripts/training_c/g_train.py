"""三卡 G 组。压测在零学习率下完成，正式训练重新创建优化器。"""

import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import f3_train as sync
import torch
import torch.distributed as dist
from batch16 import SEED
from dense_batch import adjust
from f3_plan import rate
from f_check import dataset
from f_step import backward, prepare, shuffled_sizes, view
from g_data import ROOT
from g_plan import divergence_point, plan, ranking
from train16 import DEVICE, log, memory, old, setup

OUT = ROOT / "G"
sync.OUT = OUT
LR = 5e-5
LAMBDA = 0.10


def gather(x):
    values = [None] * 3
    dist.all_gather_object(values, x)
    return values


def load():
    ds = dataset()
    links = json.loads((ROOT / "pairs.json").read_bytes())
    for row in old.read_rows(ROOT / "train.jsonl"):
        k = row["id"]
        if k in ds.rows or not k.startswith("G-train-"):
            raise ValueError(k)
        ds.rows[k] = row
        # 合成图像统一尺寸。编码时仍按实际长度调整激活重算。
    sizes = {k: v[0] for k, v in ds.sizes.items()}
    sizes.update({k: 900 for k in ds.rows if k not in ds.sizes})
    other = shuffled_sizes()
    costs = {
        k: n + (other[k][0] if k in other else 0)
        for k, n in sizes.items()
        if not k.endswith("-1") or not k.startswith("G-train-")
    }
    for k, p in links.items():
        if ds.rows[k]["payload"]["question"] != ds.rows[p]["payload"]["question"]:
            raise ValueError(k)
        costs[k] += sizes[p]
    if len(costs) != 8344 or len(other) != 2620 or len(links) != 824 or set(other) & set(links):
        raise ValueError("样本计数错误")
    schedule = plan(costs)
    if sorted(k for s in schedule for g in s for k in g) != sorted(costs):
        raise ValueError("覆盖错误")
    return ds, links, schedule


def encode(ds, links, k):
    if k not in links:
        return prepare(ds, [k])

    def one(key):
        if key in ds.sizes:
            return ds.batch([key])
        from batch16 import collate

        row = ds.rows[key]
        x, _ = ds.enc.inputs(row, Path.cwd())
        return collate([(x, ds.enc.target(row))], ds.enc.tokenizer.pad_token_id)

    a, b = one(k), one(links[k])
    spec = divergence_point(a[1][0].tolist(), b[1][0].tolist())
    return a, b, spec


def micro(model, layers, batch, n, coef):
    a, b, spec = batch
    if not isinstance(spec, tuple):
        adjust(layers, batch, coef)
        metrics = backward(model, batch, n)
        return torch.cat([metrics, metrics.new_zeros(1)])
    pos, yes, no = spec
    stats = torch.zeros(5, device=DEVICE)
    for sample, correct, wrong in ((a, yes, no), (b, no, yes)):
        adjust(layers, [sample], coef)
        ce, logits = view(model, sample)
        hinge = ranking(logits[0, pos], correct, wrong)
        loss = ce + LAMBDA * hinge
        (loss / (2 * n)).backward()
        stats[[0, 1, 4]] += torch.stack([loss.detach(), ce.detach(), hinge.detach()]) / 2
        del logits, ce, hinge, loss
    return stats


def pressure(ds, links, model, params, opt, layers, rank, coef):
    # 每卡测最长序列、最长回答、真实反事实、合成反事实和常规样本。
    audit = shuffled_sizes()
    choices = [
        max(audit, key=lambda k: max(ds.sizes[k][0], audit[k][0])),
        max(ds.sizes, key=lambda k: ds.sizes[k][1]),
        max((k for k in links if k in ds.sizes), key=lambda k: ds.sizes[k][0] + ds.sizes[links[k]][0]),
        f"G-train-{rank:04d}-0",
        max((k for k in ds.sizes if k not in audit and k not in links), key=lambda k: ds.sizes[k][0]),
    ]
    opt.param_groups[0]["lr"] = 0.0
    reports = []
    for i, keys in enumerate((choices, choices[::-1])):
        torch.cuda.reset_peak_memory_stats()
        opt.zero_grad(set_to_none=True)
        acc = torch.zeros(5, device=DEVICE)
        for k in keys:
            acc += micro(model, layers, encode(ds, links, k), len(keys), coef)
        norm = sync.synchronize(params, len(keys), len(keys) * 3)
        opt.step()
        torch.cuda.synchronize()
        if not torch.isfinite(acc).all() or not math.isfinite(norm) or len(opt.state) != len(params):
            raise ValueError("三卡压测失败")
        result = gather(dict(ids=keys, rank=rank, round=i + 1, loss=acc.tolist(), grad_norm=norm, **memory()))
        reports.append(result)
        if rank == 0:
            log(pressure=result)
    return reports


def update(ds, links, model, layers, keys, pool, opt, coef):
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    for attempt in range(2):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(5, device=DEVICE)
        fut = pool.submit(encode, ds, links, keys[0])
        try:
            for i, k in enumerate(keys):
                batch = fut.result()
                if i + 1 < len(keys):
                    fut = pool.submit(encode, ds, links, keys[i + 1])
                total += micro(model, layers, batch, len(keys), 0.0 if attempt else coef)
            return total.tolist(), attempt
        except torch.cuda.OutOfMemoryError:
            if attempt:
                raise
            fut.cancel()
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
    raise RuntimeError("重试失败")


def train(rank):
    ds, links, schedule = load()
    model, params, opt = setup()
    layers = [m for m in model.modules() if type(m).__name__ == "Qwen3_5DecoderLayer"]
    if len(layers) != 24 or sum(p.numel() for p in params) != 16819200:
        raise ValueError("结构不符")
    coef = json.loads(Path("training_f3/dense/tuning.json").read_bytes())["coef"]
    start = int(os.getenv("G_RESUME", "0"))
    if start:
        if json.loads((OUT / "order.json").read_bytes()) != schedule or not 0 < start < len(schedule):
            raise ValueError("无效续训点")
        sync.restore(model, opt, start, rank)
    else:
        record = pressure(ds, links, model, params, opt, layers, rank, coef)
        peak = max(x["peak_gib"] for group in record for x in group)
        if rank == 0:
            old.dump(ROOT / "pressure.json", dict(rounds=record, peak=peak))
        if peak > 21.9:
            raise RuntimeError("压测超出安全余量")
        opt.zero_grad(set_to_none=True)
        del opt
        gc.collect()
        torch.cuda.empty_cache()
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
        torch.manual_seed(SEED + rank)
        if rank == 0:
            old.dump(OUT / "order.json", schedule)
            old.dump(
                OUT / "config.json",
                dict(
                    total=len(schedule),
                    base=os.environ["BASE"],
                    lr=LR,
                    effective_batch=24,
                    rank=16,
                    alpha=32,
                    world=3,
                    cf_weight=LAMBDA,
                    margin=1.0,
                    real_pairs=344,
                    synthetic_pairs=480,
                    order_pairs=2620,
                    coef=coef,
                ),
            )
            (ROOT / "stage").write_text("train\n")
    dist.barrier()
    seen = sum(len(g) for s in schedule[:start] for g in s)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for step in range(start + 1, len(schedule) + 1):
            t = time.monotonic()
            slots = schedule[step - 1]
            group = slots[rank]
            keys = sum(slots, [])
            n = len(keys)
            torch.cuda.reset_peak_memory_stats()
            vals, retry = update(ds, links, model, layers, group, pool, opt, coef)
            if not all(math.isfinite(v) for v in vals):
                raise ValueError("损失溢出")
            norm = sync.synchronize(params, len(group), n)
            lr = rate(step, len(schedule), LR)
            opt.param_groups[0]["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            reports = gather(dict(vals=vals, retry=retry, **memory()))
            seen += n
            if rank == 0:
                v = [sum(t["vals"][j] for t in reports) for j in range(5)]
                cf = sum(k in links for k in keys)
                inv = sum(k in shuffled_sizes() for k in keys)
                row = dict(
                    step=step,
                    total=len(schedule),
                    seen=seen,
                    n=n,
                    batch=list(map(len, slots)),
                    cf=cf,
                    inv=inv,
                    lr=lr,
                    loss=v[0] / n,
                    sft=v[1] / n,
                    cf_hinge=v[4] / max(1, cf),
                    answer_kl=v[2] / max(1, inv),
                    citation_kl=v[3] / max(1, inv),
                    grad_norm=norm,
                    seconds=round(time.monotonic() - t, 2),
                    gpu=reports,
                )
                with (OUT / f"steps-from-{start}.jsonl").open("a") as fp:
                    print(json.dumps(row), file=fp)
                log(**row)
            if step == 1 or step % 40 == 0 or step == len(schedule):
                sync.save(model, opt, step, rank)
    if seen != 8344:
        raise ValueError(seen)
    if rank == 0:
        old.save_adapter(model, OUT / "epoch-1")
        path = OUT / "epoch-1/adapter_model.safetensors"
        if sync.digest(path) != sync.digest(OUT / f"step-{len(schedule):04d}" / path.name):
            raise ValueError("末步权重不一致")
        old.dump(OUT / "done.json", dict(steps=len(schedule), seen=seen, sha256=sync.digest(path)))
    dist.barrier()


if __name__ == "__main__":
    if torch.cuda.device_count() != 1 or int(os.environ["WORLD_SIZE"]) != 3:
        raise RuntimeError("三卡映射错误")
    torch.cuda.set_device(DEVICE)
    torch.cuda.set_per_process_memory_fraction(0.935)
    dist.init_process_group("nccl", device_id=DEVICE)
    try:
        train(dist.get_rank())
    finally:
        dist.destroy_process_group()
