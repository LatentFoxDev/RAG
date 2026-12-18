"""载入原三卡完整状态，实测吞吐量，使用混合批量继续 F 组。"""

import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.distributed as dist
from batch16 import SEED, epoch
from dense_batch import adjust, encode, step
from dense_plan import batches, distribute, fixed24
from f3_plan import rate
from f3_train import OUT, restore, save, synchronize
from f_check import dataset
from f_step import shuffled_sizes
from train16 import DEVICE, LR, log, memory, old, setup

PREVIOUS = Path("training_f3/dense")
FIXED_FROM = int(os.environ.get("FIXED_FROM", 0))
RUN = Path("training_f3/batch24") if FIXED_FROM else PREVIOUS
SWITCH = int(os.environ["SWITCH"])
BEGIN = int(os.environ.get("BEGIN", SWITCH))


def gather(data):
    reports = [None] * 3
    dist.all_gather_object(reports, data)
    return reports


def clean(opt):
    opt.zero_grad(set_to_none=True)
    gc.collect()
    torch.cuda.empty_cache()


def trial(model, params, opt, layers, parts, coef, n):
    clean(opt)
    logs = []
    for iteration in range(2):
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        total = torch.zeros(4, device=DEVICE)
        for b in parts:
            kept = adjust(layers, b, coef)
            total += step(model, b, n)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        torch.cuda.synchronize()
        logs.append(
            dict(
                seconds=round(time.monotonic() - start, 3),
                loss=total.tolist(),
                norm=norm.item(),
                keep=kept,
                **memory(),
            )
        )
    return dict(**logs[-1], cold=logs[0]["seconds"], rows_s=n / logs[-1]["seconds"])


def probe(ds, rest, audit, model, params, opt, layers, rank):
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    # 各卡使用完全相同的样本，关闭丢弃以检查双视图对齐及损失。
    drops = [m for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    for m in drops:
        m.eval()
    pairs = sorted((k for k in rest if k in audit), key=lambda k: abs(ds.sizes[k][0] - 11000))[:2]
    plain = sorted(
        (k for k in rest if k not in audit and ds.sizes[k][2]), key=lambda k: abs(ds.sizes[k][0] - 5500)
    )[:4]
    sample = encode(ds, [pairs[0]])
    # 两次同形计算只改变保存激活值的层数，估算每层每词元显存。
    m0 = trial(model, params, opt, layers, [sample], 0, 1)
    m1 = trial(model, params, opt, layers, [sample], 0.00022, 1)
    coef = max(0.000025, (m1["peak_gib"] - m0["peak_gib"]) / max(1, m1["keep"]) / ds.sizes[pairs[0]][0])
    log(rank=rank, calibration=[m0, m1], per_layer=coef)
    result = dict(coef=coef, calibration=[m0, m1])
    for name, keys, options in [("pair", pairs, [1, 1, 2]), ("plain", plain, [1, 2, 4])]:
        cap = options[rank]
        parts = [encode(ds, keys[i : i + cap]) for i in range(0, len(keys), cap)]
        try:
            stats = trial(model, params, opt, layers, parts, coef if rank else 0, len(keys))
        except torch.cuda.OutOfMemoryError:
            stats = dict(oom=True)
        clean(opt)
        stats.update(cap=cap, rank=rank, ids=keys)
        reports = gather(stats)
        if reports[0].get("oom"):
            raise RuntimeError("基准批量显存不足")
        good = []
        for s in reports:
            if s.get("oom"):
                continue
            s["consistent"] = all(
                math.isclose(x, y, rel_tol=0.055, abs_tol=0.05)
                for x, y in zip(s["loss"], reports[0]["loss"], strict=True)
            )
            if s["consistent"] and s["peak_gib"] <= 21.6 and s["reserved_gib"] <= 22.35:
                good.append(s)
        fastest = max(s["rows_s"] for s in good)
        pick = max((s for s in good if s["rows_s"] >= 0.96 * fastest), key=lambda s: s["peak_gib"])
        result[name] = dict(records=reports, cap=pick["cap"], retain=bool(pick["rank"]))
        if rank == 0:
            log(kind=name, chosen=pick["rank"], rates=[s.get("rows_s") for s in reports])
    model.train()
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state(gpu)
    clean(opt)
    return result


def accumulate(ds, parts, n, model, opt, layers, tuning, pool):
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
    for attempt in range(3):
        opt.zero_grad(set_to_none=True)
        total = torch.zeros(4, device=DEVICE)
        held = []
        future = pool.submit(encode, ds, parts[0])
        retry = False
        for i, ids in enumerate(parts):
            b = future.result()
            if i + 1 < len(parts):
                future = pool.submit(encode, ds, parts[i + 1])
            policy = tuning["pair" if b[1] is not None else "plain"]
            coef = tuning["coef"] if policy["retain"] and not attempt else 0
            held.append(adjust(layers, b, coef))
            try:
                total += step(model, b, n)
            except torch.cuda.OutOfMemoryError:
                if attempt == 2:
                    raise
                future.cancel()
                retry = True
                break
        if not retry:
            return total.tolist(), held, [len(g) for g in parts], attempt
        clean(opt)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state(gpu)
        if attempt == 1:
            parts = [[k] for group in parts for k in group]
    raise RuntimeError("重试失败")


def run(rank):
    ds = dataset()
    orig = epoch(ds.sizes)
    audit = shuffled_sizes()
    if orig != json.loads((OUT / "order.json").read_bytes()) or not SWITCH <= BEGIN:
        raise ValueError("旧计划不一致")
    rest = sum(orig[SWITCH:], [])
    model, params, opt = setup()
    restore(model, opt, BEGIN, rank)
    if len(opt.state) != len(params) or any(int(s["step"]) != BEGIN - 300 for s in opt.state.values()):
        raise RuntimeError("优化器恢复失败")
    layers = [m for m in model.modules() if type(m).__name__ == "Qwen3_5DecoderLayer"]
    if len(layers) != 24 or not all(m.gradient_checkpointing for m in layers):
        raise RuntimeError("语言层检查失败")
    log(rank=rank, restored=BEGIN, remaining_at_switch=len(rest))
    config = PREVIOUS / "tuning.json"
    if FIXED_FROM and not config.exists():
        raise ValueError("缺少原压测配置")
    if config.exists():
        tuning = json.loads(config.read_bytes())
        if tuning["switch"] != SWITCH:
            raise ValueError("切换点不一致")
    else:
        options = gather(probe(ds, rest, audit, model, params, opt, layers, rank))
        tuning = options[0]
        tuning["coef"] = max(r["coef"] for r in options)
        tuning["switch"] = SWITCH
        if rank == 0:
            old.dump(config, tuning)
        dist.barrier()
    pcap, cap = tuning["pair"]["cap"], tuning["plain"]["cap"]
    plan = distribute(rest, ds.sizes, audit, pcap, SEED + SWITCH)
    if FIXED_FROM:
        if not SWITCH <= FIXED_FROM <= BEGIN or plan != json.loads((PREVIOUS / "order.json").read_bytes()):
            raise ValueError("原动态计划或切换点不符")
        plan = fixed24(plan, FIXED_FROM - SWITCH, ds.sizes, audit)
        if sorted(k for slot in plan for group in slot for k in group) != sorted(rest):
            raise ValueError("重组后数据有变化")
    stop = SWITCH + len(plan)
    if not SWITCH <= BEGIN <= stop:
        raise ValueError("续训起点越界")
    already = sum(orig[:SWITCH], []) + [k for slot in plan[: BEGIN - SWITCH] for g in slot for k in g]
    seen = len(already)
    pairs = sum(k in audit for k in already)
    if FIXED_FROM:
        previous_log = (
            PREVIOUS / f"steps-from-{SWITCH}.jsonl"
            if BEGIN == FIXED_FROM
            else RUN / f"steps-from-{FIXED_FROM}.jsonl"
        )
        checkpoint = next(
            row for row in map(json.loads, previous_log.read_bytes().splitlines()) if row["step"] == BEGIN
        )
        if (checkpoint["seen"], checkpoint["paired_seen"]) != (seen, pairs):
            raise ValueError("已训练样本统计与快照不一致")
    if rank == 0:
        old.dump(RUN / "order.json", plan)
        old.dump(
            RUN / "config.json",
            dict(
                switch=SWITCH,
                fixed_from=FIXED_FROM,
                effective_batch=24 if FIXED_FROM else None,
                resumed_at=BEGIN,
                rows_at_resume=seen,
                total=stop,
                plain_cap=cap,
                pair_cap=pcap,
                prior_rows=sum(map(len, orig[:SWITCH])),
                remaining=len(rest),
                lr_by="sample_progress",
                optimizer_restored=True,
                world_size=3,
                global_batches=[sum(map(len, g)) for g in plan],
            ),
        )
        log(steps=stop, seen=seen, pairs=pairs, plain=cap, paired=pcap)
    dist.barrier()
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(BEGIN - SWITCH, len(plan)):
            begin = time.monotonic()
            slots = plan[i]
            local = slots[rank]
            n = sum(map(len, slots))
            parts = list(batches(local, ds.sizes, audit, pcap, cap))
            torch.cuda.reset_peak_memory_stats()
            vals, held, micros, retry = accumulate(ds, parts, len(local), model, opt, layers, tuning, pool)
            if sum(micros) != len(local) or not all(map(math.isfinite, vals)):
                raise ValueError((rank, micros, vals))
            norm = synchronize(params, len(local), n)
            # 以原学习率曲线的样本进度为基准，更新批量仅由新计划决定。
            lr = rate(min(1 + seen / 16, len(orig)), len(orig), LR)
            opt.param_groups[0]["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            reports = gather(dict(vals=vals, held=held, micros=micros, retry=retry, **memory()))
            count = sum(k in audit for g in slots for k in g)
            seen += n
            pairs += count
            index = SWITCH + i + 1
            if rank == 0:
                v = [sum(s["vals"][j] for s in reports) for j in range(4)]
                elapsed = time.monotonic() - begin
                row = dict(
                    step=index,
                    total=stop,
                    seen=seen,
                    paired_seen=pairs,
                    views=seen + pairs,
                    pairs=count,
                    batch=list(map(len, slots)),
                    global_batch=n,
                    lr=lr,
                    loss=v[0] / n,
                    sft=v[1] / n,
                    grad_norm=norm,
                    answer_kl=v[2] / count if count else None,
                    citation_kl=v[3] / count if count else None,
                    seconds=round(elapsed, 3),
                    rows_s=round(n / elapsed, 3),
                    **{
                        k: [s[k] for s in reports]
                        for k in ("held", "micros", "retry", "peak_gib", "reserved_gib")
                    },
                )
                with (RUN / f"steps-from-{BEGIN}.jsonl").open("a") as f:
                    print(json.dumps(row), file=f, flush=True)
                log(**row)
            if index == BEGIN + 1 or index % (8 if FIXED_FROM else 20) == 0 or index == stop:
                save(model, opt, index, rank)
    if (seen, pairs) != (7864, 2620):
        raise RuntimeError((seen, pairs))
    if rank == 0:
        old.save_adapter(model, OUT / "epoch-1")
        old.dump(
            OUT / "done.json",
            dict(
                steps=stop,
                seen=seen,
                paired_seen=pairs,
                optimizer_reset_at=300,
                dynamic_at=SWITCH,
                fixed24_at=FIXED_FROM,
            ),
        )
    dist.barrier()


if __name__ == "__main__":
    if torch.cuda.device_count() != 1 or int(os.environ["WORLD_SIZE"]) != 3:
        raise RuntimeError("三卡映射错误")
    torch.cuda.set_device(DEVICE)
    torch.cuda.set_per_process_memory_fraction(0.935)
    dist.init_process_group("nccl", device_id=DEVICE)
    try:
        run(dist.get_rank())
    finally:
        dist.destroy_process_group()
