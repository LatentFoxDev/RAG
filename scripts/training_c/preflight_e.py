"""离线预检。禁用 CUDA，按真实基座的结构验证秩映射，不训练权重。"""

import json
import os
from pathlib import Path

import torch
from batch16 import epoch
from evidence_rank import DATA_SHA, allocate, select
from sizes import data, encoder
from train16 import attach_lora
from transformers import AutoConfig, AutoModelForImageTextToText

meta, rows = data("C16")
cases = select(rows)
assert meta["sha256"] == DATA_SHA and len(cases) == 32
base = os.environ["BASE"]
conf = AutoConfig.from_pretrained(base, local_files_only=True)
types = conf.text_config.layer_types
ranks = allocate(types, list(range(len(types))))
with torch.device("meta"):
    model = AutoModelForImageTextToText.from_config(conf, dtype=torch.bfloat16, attn_implementation="sdpa")
    model, params, n = attach_lora(model, ranks)
print("结构预检", n, sum(p.numel() for p in params), ranks, flush=True)
enc = encoder()
for triple in (cases[0], cases[-1]):
    tails = []
    for row in triple[:3]:
        encoded, _ = enc.inputs(row, Path.cwd())
        tails.append(encoded["input_ids"][0, -8:].tolist())
    assert tails[0] == tails[1] == tails[2]
sizes = json.loads(Path("training_c/C16-sizes.json").read_bytes())["sizes"]
assert epoch(sizes) == json.loads(Path("training_c/C/order.json").read_bytes())
print("训练样本顺序、分层配额、干预及对照输入校验通过", len(cases), flush=True)
