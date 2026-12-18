"""保持 C 组的 492 个更新及学习率，额外编码 2620 份真实检索乱序视图。"""

import gc
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from batch16 import EFFECTIVE, SEED, bucket, epoch
from f_check import DIGEST, RUN, dataset
from f_consistency import SEED_F, WEIGHTS
from f_step import backward, groups, paired, prepare
from sizes import HERE
from train16 import DEVICE, LR, log, memory, old, setup

OUT = RUN / "F"


def accumulate(ds, keys, limits, model, opt, pool):
    gpu_state, cpu_state = torch.cuda.get_rng_state(), torch.get_rng_state()
    while True:
        opt.zero_grad(set_to_none=True)
        batches = list(groups(ds, keys, limits))
        total = torch.zeros(4, device=DEVICE)
        pending = pool.submit(prepare, ds, batches[0])
        retry = False
        for i, ids in enumerate(batches):
            batch = pending.result()
            if i + 1 < len(batches):
                pending = pool.submit(prepare, ds, batches[i + 1])
            try:
                total += backward(model, batch, len(keys))
            except torch.cuda.OutOfMemoryError:
                if len(ids) == 1:
                    raise
                limits[bucket(ds.sizes[ids[0]])] = len(ids) // 2
                pending.cancel()
                retry = True
                break
        if not retry:
            return total.tolist(), [len(v) for v in batches]
        opt.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_rng_state(gpu_state)
        torch.set_rng_state(cpu_state)
        log(replay=keys, limits=limits)


def train(ds, model, params, opt):
    pressure = json.loads((RUN / "pressure.json").read_bytes())
    if pressure["sha256"] != DIGEST or pressure["pair_microbatch"] != 1:
        raise ValueError("未通过 F 组压测")
    limits = pressure["limits"]
    plan = epoch(ds.sizes)
    warm = math.ceil(len(plan) * 0.05)
    config = json.loads((HERE / "C/training-config.json").read_bytes())
    expected = dict(
        data=ds.meta,
        steps=len(plan),
        effective_batch=EFFECTIVE,
        seed=SEED,
        lr=LR,
        warmup_steps=warm,
        epochs=1,
        rank=16,
        alpha=32,
        dropout=0.05,
        weight_decay=0.01,
        base=os.environ["BASE"],
        adapter=None,
        vision_frozen=True,
        max_pixels=458752,
        prompt="concise",
        image_position="first",
        precision="bf16",
        gpu=torch.cuda.get_device_name(),
        max_length=max(s[0] for s in ds.sizes.values()),
        microbatch_caps=limits,
    )
    if expected != config:
        raise ValueError([k for k in expected if expected[k] != config.get(k)])
    OUT.mkdir()
    config.update(
        arm="F",
        pair_seed=SEED_F,
        paired_origin="real_top8",
        paired_rows=2620,
        views=10484,
        pair_microbatch=1,
        answer_kl=WEIGHTS[0],
        citation_kl=WEIGHTS[1],
        pair_sft_weights=[0.5, 0.5],
        direction="seeded-one-way-stop-gradient",
    )
    old.dump(OUT / "training-config.json", config)
    old.dump(OUT / "order.json", plan)
    seen = paired_seen = 0
    with ThreadPoolExecutor(max_workers=1) as pool, (OUT / "steps.jsonl").open("x") as out:
        for i, keys in enumerate(plan):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            values, micros = accumulate(ds, keys, limits, model, opt, pool)
            if not all(map(math.isfinite, values)) or sum(micros) != len(keys):
                raise RuntimeError((keys, values))
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            decay = max(0.20, 1 - (i - warm) / max(1, len(plan) - warm))
            lr = LR * ((i + 1) / warm if i < warm else decay)
            opt.param_groups[0]["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            seen += len(keys)
            count = sum(paired(ds, k) for k in keys)
            paired_seen += count
            record = dict(
                step=i + 1,
                total=len(plan),
                seen=seen,
                paired_seen=paired_seen,
                views=seen + paired_seen,
                pairs=count,
                microbatches=micros,
                lr=lr,
                loss=values[0] / len(keys),
                sft=values[1] / len(keys),
                answer_kl=values[2] / count if count else None,
                citation_kl=values[3] / count if count else None,
                grad_norm=norm.item(),
                seconds=round(time.monotonic() - start, 2),
                **memory(),
            )
            print(json.dumps(record), file=out, flush=True)
            log(**record)
            if (i + 1) % 50 == 0:
                old.save_adapter(model, OUT / f"step-{i + 1:04d}")
    if (seen, paired_seen) != (7864, 2620):
        raise RuntimeError((seen, paired_seen))
    old.save_adapter(model, OUT / "epoch-1")
    old.dump(OUT / "done.json", dict(steps=len(plan), seen=seen, paired_seen=paired_seen, limits=limits))


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.935)
    train(dataset(), *setup())
