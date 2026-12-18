"""用真实的双视图、最长输入与最长回答检查梯度及 Adam 状态下的显存峰值。"""

import gc
import json
import time

import torch
from batch16 import buckets, forward
from f_check import DIGEST, RUN, dataset
from f_consistency import distributions
from f_step import backward, paired, prepare, shuffled_sizes, view
from sizes import HERE
from train16 import DEVICE, log, memory, setup, verify


def probe(ds, model, params, opt):
    verify(ds, model)
    opt.param_groups[0]["lr"] = 0.0
    for p in params:
        p.grad = torch.zeros_like(p)
    opt.step()
    limits = json.loads((HERE / "pressure.json").read_bytes())["limits"]
    records = []
    pairs = [k for k in ds.sizes if paired(ds, k)]
    plain = {k: v for k, v in ds.sizes.items() if not paired(ds, k)}
    cases = {
        "pair-long": [max(pairs, key=ds.sizes.get)],
        "pair-answer": [max(pairs, key=lambda k: ds.sizes[k][1])],
    }
    cases["pair-shift"] = [max(pairs, key=lambda k: abs(shuffled_sizes()[k][0] - ds.sizes[k][0]))]
    for group, ids in buckets(plain).items():
        cases[group] = sorted(ids, key=ds.sizes.get, reverse=True)[: limits[group]]
    for group, ids in cases.items():
        batch = prepare(ds, ids)
        if group.startswith("pair"):
            model.eval()
            with torch.no_grad():
                for b, flag in zip(batch[:2], [False, True], strict=True):
                    ce, logits = view(model, b)
                    torch.testing.assert_close(ce, forward(model, b, DEVICE).sum(), rtol=0.005, atol=0.005)
                    answers, refs = distributions(logits, batch[2], flag)
                    if not all(torch.isfinite(v).all() for v in (answers, refs)):
                        raise ValueError("非有限输出")
                    del answers, refs, ce, logits
            model.train()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            opt.zero_grad(set_to_none=False)
            torch.cuda.synchronize()
            start = time.monotonic()
            values = backward(model, batch, len(ids))
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            torch.cuda.synchronize()
            seconds = time.monotonic() - start
            if not torch.isfinite(values).all() or norm <= 0:
                raise RuntimeError(group)
            if group.startswith("pair") and not (values[2:] > 0).all():
                raise RuntimeError("未检测到双视图一致性信号")
        record = dict(
            group=group,
            n=len(ids),
            ids=ids,
            length=batch[0][0]["input_ids"].size(1),
            tail=batch[0][1].size(1),
            seconds=round(seconds, 3),
            grad=norm.item(),
            losses=values.tolist(),
            **memory(),
        )
        log(probe=record)
        if record["peak_gib"] > 21.5 or record["reserved_gib"] > 22.25:
            raise RuntimeError("显存安全余量不足")
        records.append(record)
        del batch
    return dict(sha256=DIGEST, limits=limits, pair_microbatch=1, records=records)


if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(0.935)
    if json.loads((RUN / "audit.json").read_bytes())["sha256"] != DIGEST:
        raise ValueError("对齐校验未通过")
    result = probe(dataset(), *setup())
    with (RUN / "pressure.json").open("x") as out:
        json.dump(result, out, indent=2)
