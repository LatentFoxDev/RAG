"""仅针对跨页题做额外的两个独立乱序和一组保号对照，结果分开报告。"""

import hashlib
import json
import random
from pathlib import Path

from position_eval import DIGEST, IDS, reorder


def supplement(rows, first):
    used = {k: {next(s for s in IDS if m[s] == "P1")} for k, m in first.items()}
    for name, seed in (("fixed-m", None), ("extra1", 20261215), ("extra2", 20261216)):
        rng = random.Random(seed or 0)
        for row in rows:
            if row["origin"] != "multipage":
                continue
            k = row["id"]
            if seed is None:
                m = first[k]
            else:
                while True:
                    order = rng.sample(IDS, len(IDS))
                    if order[0] not in used[k] and all(a != b for a, b in zip(order, IDS, strict=True)):
                        break
                used[k].add(order[0])
                m = dict(zip(order, IDS, strict=True))
            new = reorder(row, m, keep_ids=seed is None)
            new["id"] = name + "~" + k
            yield new, m


def main():
    d = Path("training_c/position-20261214/data")
    config = json.loads((d / "mapping.json").read_bytes())
    if config["original"] != DIGEST:
        raise ValueError("评估指纹错误")
    import os

    data = Path(os.environ["HOLD"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("原始答题包有变化")
    rows = list(map(json.loads, data.splitlines()))
    maps = {}
    with (d / "multi.jsonl").open("x", encoding="utf8") as out:
        for item, m in supplement(rows, config["old_to_new"]):
            maps[item["id"]] = m
            print(json.dumps(item, ensure_ascii=False, separators=(",", ":")), file=out)
    if len(maps) != 30:
        raise ValueError("跨页测试数量错误")
    with (d / "multi-map.json").open("x") as out:
        json.dump(maps, out, indent=2)


if __name__ == "__main__":
    main()
