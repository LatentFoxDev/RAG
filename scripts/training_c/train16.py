"""C 组定秩和 E 组按层分配秩的单卡 LoRA 训练器。各组独立加载原始权重。"""

import gc
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from batch16 import EFFECTIVE, SEED, bucket, buckets, collate, epoch, forward, parts
from peft import LoraConfig, get_peft_model
from sizes import HERE, data, encoder

from scripts import train_local_vlm as old

DEVICE = torch.device("cuda:0")
GIB = 1024**3
OUT = HERE / "C"
LR = 8e-5


def log(**fields):
    print(json.dumps(dict(time=time.strftime("%F %T"), **fields)), flush=True)


def attach_lora(m, ranks=None):
    options = {}
    if ranks is not None:
        from evidence_rank import patterns

        options = patterns(ranks)
    n = sum(p.numel() for p in m.parameters())
    if not (m.config.model_type == "qwen3_5" and 1_000_000_000 < n <= 2_500_000_000):
        raise ValueError(n)
    modules = old.LORA_LAYERS["qwen3_5"].format(layer=r"\d+")
    m = get_peft_model(
        m,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=modules,
            bias="none",
            task_type="CAUSAL_LM",
            **options,
        ),
    )
    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    m.train()
    trainable = {name: p for name, p in m.named_parameters() if p.requires_grad}
    if not trainable or any(
        not re.fullmatch(rf"{modules}\.lora_[AB]\.[^.]+\.weight", name) for name in trainable
    ):
        raise RuntimeError("检测到语言模型 LoRA 以外的可训练参数")
    if ranks is not None:
        from evidence_rank import verify_adapter

        verify_adapter(m, ranks)
    return m, list(trainable.values()), n


def setup(ranks=None):
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    old.accelerate_gated_delta()
    m, params, n = attach_lora(old.model_load(Path(os.environ["BASE"]), DEVICE), ranks)
    log(base=n, trainable=sum(p.numel() for p in params), gpu=torch.cuda.get_device_name())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, fused=True)
    return m, params, opt


class Dataset:
    def __init__(self, name):
        self.meta, rows = data(name)
        self.rows = {r["id"]: r for r in rows}
        info = json.loads((HERE / f"{name}-sizes.json").read_bytes())
        self.sizes = info["sizes"]
        if info["sha256"] != self.meta["sha256"] or self.rows.keys() != self.sizes.keys():
            raise ValueError("长度表与数据不一致")
        self.enc = encoder()

    def encode(self, k):
        row = self.rows[k]
        x, _ = self.enc.inputs(row, Path.cwd())
        y = self.enc.target(row)
        actual = [x["input_ids"].numel() + y.numel(), y.numel(), len(row["images"])]
        if actual != self.sizes[k]:
            raise ValueError((k, actual, self.sizes[k]))
        return x, y

    def batch(self, ids):
        return collate([self.encode(k) for k in ids], self.enc.tokenizer.pad_token_id)


def verify(ds, m):
    # 对照原始逐条损失，关闭 dropout，覆盖非等长多图输入和文本输入。
    m.eval()
    for image in (False, True):
        keys = sorted((k for k, s in ds.sizes.items() if bool(s[2]) == image), key=ds.sizes.get)
        ids = [keys[0], keys[12]]
        with torch.no_grad():
            actual = forward(m, ds.batch(ids), DEVICE)
            expected = torch.stack([old.compute_loss(m, *ds.encode(k), DEVICE) for k in ids])
        log(check=ids, batch=actual.tolist(), single=expected.tolist())
        torch.testing.assert_close(actual, expected, rtol=0.03, atol=0.04)
    m.train()


def memory():
    return dict(
        peak_gib=round(torch.cuda.max_memory_allocated() / GIB, 3),
        reserved_gib=round(torch.cuda.max_memory_reserved() / GIB, 3),
    )


def run_probe(ds, ids, m, params):
    batch = ds.batch(ids)
    torch.cuda.reset_peak_memory_stats()
    times = []
    # 第一遍包含各形状首次编译开销。显存取两遍的峰值，吞吐取第二遍。
    for _ in range(2):
        for p in params:
            p.grad.zero_()
        torch.cuda.synchronize()
        t0 = time.monotonic()
        value = forward(m, batch, DEVICE).mean()
        value.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        torch.cuda.synchronize()
        times.append(time.monotonic() - t0)
    elapsed = times[-1]
    return dict(
        n=len(ids),
        first_seconds=round(times[0], 3),
        seconds=round(elapsed, 3),
        rows_s=round(len(ids) / elapsed, 4),
        loss=value.item(),
        grad_norm=norm.item(),
        max_length=batch[0]["input_ids"].shape[1],
        max_target=batch[1].shape[1],
        **memory(),
    )


def probe(ds, m, params, opt, smoke):
    verify(ds, m)
    # 以零学习率创建 Adam 状态，保留梯度内存，模拟累积过程的峰值。
    opt.param_groups[0]["lr"] = 0.0
    for p in params:
        p.grad = torch.zeros_like(p)
    opt.step()
    shortest = sorted((k for k, s in ds.sizes.items() if s[2]), key=ds.sizes.get)[:2]
    log(warmup=run_probe(ds, shortest, m, params))
    if smoke:
        return
    limits, records = {}, []
    for group, ids in sorted(buckets(ds.sizes).items()):
        by_length = sorted(ids, key=ds.sizes.get, reverse=True)
        by_tail = max(ids, key=lambda k: ds.sizes[k][1])
        good = []
        for n in (1, 2, 4, 8, 16):
            if n > len(ids) or (n == 16 and group != "text"):
                break
            gc.collect()
            torch.cuda.empty_cache()
            selected = by_length[:n]
            if n > 1 and by_tail not in selected:
                selected[-1] = by_tail
            try:
                result = run_probe(ds, selected, m, params)
            except torch.cuda.OutOfMemoryError:
                result = dict(n=n, oom=True, **memory())
            result.update(group=group, ids=selected)
            log(pressure=result)
            records.append(result)
            if result.get("oom"):
                gc.collect()
                torch.cuda.empty_cache()
                if n == 1:
                    raise RuntimeError(f"{group} 单条样本显存不足")
                break
            if n > 1 and (result["peak_gib"] > 21.5 or result["reserved_gib"] > 22.25):
                break
            good.append(result)
            if result["peak_gib"] >= 20.5:
                break
        fastest = max(r["rows_s"] for r in good)
        best = max((r for r in good if r["rows_s"] >= 0.95 * fastest), key=lambda r: r["n"])
        limits[group] = best["n"]
        log(group=group, chosen=best["n"], rate=best["rows_s"])
    old.dump(HERE / "pressure.json", dict(sha256=ds.meta["sha256"], limits=limits, records=records))


def accumulate(ds, keys, limits, m, opt, executor, prepared):
    rng = torch.cuda.get_rng_state()
    cpu = torch.get_rng_state()
    while True:
        opt.zero_grad(set_to_none=True)
        sub = list(parts(keys, ds.sizes, limits))
        futures = [executor.submit(ds.batch, ids) for ids in sub] if prepared is None else prepared
        prepared = None
        total = torch.zeros((), device=DEVICE)
        retry = None
        for ids, future in zip(sub, futures, strict=True):
            loss = None
            try:
                loss = forward(m, future.result(), DEVICE).sum()
                total += loss.detach()
                (loss / len(keys)).backward()
                del loss
            except torch.cuda.OutOfMemoryError:
                del loss
                if len(ids) == 1:
                    raise
                retry = (bucket(ds.sizes[ids[0]]), len(ids) // 2)
                break
        if retry is None:
            return total.item() / len(keys), [len(ids) for ids in sub]
        for fut in futures:
            fut.cancel()
        opt.zero_grad(set_to_none=True)
        limits[retry[0]] = retry[1]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.set_rng_state(rng)
        torch.set_rng_state(cpu)
        log(replay=keys, limits=limits)


def train(ds, m, params, opt, ranks=None):
    out_dir = OUT if ranks is None else HERE / "E"
    plan = epoch(ds.sizes)
    pressure = json.loads((HERE / "pressure.json").read_bytes())
    if ds.meta["preview"] or pressure["sha256"] != ds.meta["sha256"]:
        raise ValueError("数据与压测指纹不一致")
    limits = pressure["limits"]
    warm = max(1, math.ceil(len(plan) * 0.05))
    if ranks is not None and plan != json.loads((OUT / "order.json").read_bytes()):
        raise ValueError("E 组样本顺序与 C 组不一致")
    out_dir.mkdir()
    config = dict(
        data=ds.meta,
        steps=len(plan),
        effective_batch=EFFECTIVE,
        seed=SEED,
        lr=LR,
        warmup_steps=warm,
        epochs=1,
        rank=16 if ranks is None else ranks,
        alpha=32 if ranks is None else [2 * r for r in ranks],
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
    old.dump(out_dir / "training-config.json", config)
    old.dump(out_dir / "order.json", plan)
    log(steps=len(plan), limits=limits, rows=len(ds.rows))
    seen = 0
    with ThreadPoolExecutor(max_workers=1) as executor, (out_dir / "steps.jsonl").open("x") as out:

        def prepare(keys):
            return [executor.submit(ds.batch, ids) for ids in parts(keys, ds.sizes, limits)]

        pending = prepare(plan[0])
        for i, keys in enumerate(plan):
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            mean, micros = accumulate(ds, keys, limits, m, opt, executor, pending)
            pending = prepare(plan[i + 1]) if i + 1 < len(plan) else None
            if not math.isfinite(mean) or sum(micros) != len(keys):
                raise RuntimeError((mean, keys, micros))
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            decay = max(0.20, 1 - (i - warm) / max(1, len(plan) - warm))
            lr = LR * ((i + 1) / warm if i < warm else decay)
            opt.param_groups[0]["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            seen += len(keys)
            record = dict(
                step=i + 1,
                total=len(plan),
                seen=seen,
                microbatches=micros,
                loss=mean,
                lr=lr,
                grad_norm=norm.item(),
                seconds=round(time.monotonic() - start, 2),
                **memory(),
            )
            print(json.dumps(record), file=out, flush=True)
            log(**record)
            if (i + 1) % 50 == 0:
                old.save_adapter(m, out_dir / f"step-{i + 1:04d}")
    if seen != len(ds.rows):
        raise RuntimeError(seen)
    old.save_adapter(m, out_dir / "epoch-1")
    old.dump(out_dir / "done.json", dict(steps=len(plan), seen=seen, limits=limits))


if __name__ == "__main__":
    command = sys.argv[1]
    if command not in ("smoke", "probe", "train", "train-e"):
        raise ValueError(command)
    if command == "smoke":
        torch.cuda.set_per_process_memory_fraction(0.52)
    else:
        torch.cuda.set_per_process_memory_fraction(0.935)
    dataset = Dataset("preview" if command == "smoke" else "C16")
    ranks = None
    if command == "train-e":
        from evidence_rank import DATA_SHA, RUN, allocate

        metadata = json.loads((RUN / "ranks.json").read_bytes())
        ranks = allocate(metadata["types"], metadata["scores"])
        if metadata["data"] != DATA_SHA or DATA_SHA != dataset.meta["sha256"] or ranks != metadata["ranks"]:
            raise ValueError("E 组校准与训练配置不一致")
    model, weights, optimizer = setup(ranks)
    if command in ("train", "train-e"):
        train(dataset, model, weights, optimizer, ranks)
    else:
        probe(dataset, model, weights, optimizer, command == "smoke")
