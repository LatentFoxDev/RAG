"""按真实提示词模板和图片网格计数，训练时再与正式编码逐行核对。"""
import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from scripts import train_local_vlm as old

HERE = Path("training_c")


def encoder():
    return old.Encoder(Path(os.environ["BASE"]), 458752, prompt_profile="concise", image_position="first")


def data(name):
    meta = json.loads((HERE / f"{name}.json").read_bytes())
    path = Path(f"{name}.jsonl")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"]:
            raise ValueError("数据指纹已变化")
    rows = old.read_rows(path)
    if len(rows) != meta["rows"]:
        raise ValueError("样本数错误")
    return meta, rows


class CountTokens:
    def __init__(self, processor):
        self.proc = processor
        self.apply_chat_template = processor.apply_chat_template

    @lru_cache(maxsize=65536)
    def extra(self, path):
        proc = self.proc.image_processor
        with Image.open(path) as im:
            return proc.get_number_of_image_patches(im.height, im.width) // proc.merge_size**2 - 1

    def __call__(self, *, text, images, return_tensors):
        n = len(self.proc.tokenizer(text[0])["input_ids"])
        return n + sum(self.extra(p) for p in images or [])


def measure(name):
    meta, rows = data(name)
    enc = encoder()
    enc.processor = CountTokens(enc.processor)
    sizes = {}
    with patch.object(old, "image_inputs", lambda r, d: (list(r["images"].values()), [])):
        for i, r in enumerate(rows):
            length, _ = enc.inputs(r, Path.cwd())
            y = enc.target(r).numel()
            sizes[r["id"]] = [length + y, y, len(r["images"])]
            if i % 1000 == 0:
                print(i, sizes[r["id"]], flush=True)
    for key in range(3):
        v = sorted(s[key] for s in sizes.values())
        print(key, [v[int((len(v)-1)*q)] for q in (0, .5, .9, .99, 1)])
    old.dump(HERE / f"{name}-sizes.json", dict(sha256=meta["sha256"], sizes=sizes))


if __name__ == "__main__":
    measure(sys.argv[1])
