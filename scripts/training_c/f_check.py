"""压测前在全体真实检索样本上验证目标序列与位置映射。"""

import json
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from batch16 import epoch
from f_consistency import align, pair
from sizes import HERE, CountTokens, encoder, old
from train16 import Dataset

DIGEST = "97f55dcf95acfce510e99b3043913632a39f0c87524f0a6220c8647293644b73"
RUN = Path("training_f")


def dataset():
    ds = Dataset("C16")
    if ds.meta["sha256"] != DIGEST or ds.meta["preview"] or ds.meta["hold_overlap"] != 0:
        raise ValueError("训练数据不一致")
    if epoch(ds.sizes) != json.loads((HERE / "C/order.json").read_bytes()):
        raise ValueError("样本计划与 C 不一致")
    return ds


def check(ds):
    counts = Counter()
    positions = Counter()
    reverse = 0
    for k, row in ds.rows.items():
        counts[row["origin"]] += 1
        if row["origin"] != "real_top8":
            continue
        a, b, m = pair(row)
        spec, x, y = align(ds.enc.tokenizer, a, b, m)
        if x != ds.enc.target(a).tolist() or y != ds.enc.target(b).tolist() or len(x) != ds.sizes[k][1]:
            raise ValueError(k)
        reverse += int(b is row)
        positions[(m if a is row else {v: u for u, v in m.items()})["P1"]] += 1
    if counts != ds.meta["counts"] or sum(positions.values()) != 2620:
        raise ValueError(counts)
    return dict(sha256=DIGEST, counts=counts, positions=positions, reversed=reverse)


def measure_pairs(ds):
    # 候选页处于 JSON 数组末尾时，分词器可能合并不同的标点。
    enc = encoder()
    enc.processor = CountTokens(enc.processor)
    sizes = {}
    with patch.object(old, "image_inputs", lambda r, d: (list(r["images"].values()), [])):
        for k, row in ds.rows.items():
            if row["origin"] != "real_top8":
                continue
            a, b, _ = pair(row)
            other = b if a is row else a
            length, _ = enc.inputs(other, Path.cwd())
            target = enc.target(other).numel()
            sizes[k] = [length + target, target, len(other["images"])]
            if sizes[k][1:] != ds.sizes[k][1:] or sizes[k][0] > 19200:
                raise ValueError((k, sizes[k]))
    print("乱序相对原序的长度变化", Counter(v[0] - ds.sizes[k][0] for k, v in sizes.items()))
    return sizes


if __name__ == "__main__":
    ds = dataset()
    audit = check(ds)
    audit["shuffled_sizes"] = measure_pairs(ds)
    print(audit["counts"])
    (RUN / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
