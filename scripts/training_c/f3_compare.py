"""三卡续训独立输出，引用与自动答案评分复用原 F 组评估代码。"""

import json
import sys
from pathlib import Path

import f_compare as compare

compare.RUN = Path("training_f3")


def publish(check):
    data = compare.collect(check)
    payload, text = compare.report(data, "C" if check else "CF")
    if (
        [payload["summary"][n]["C"]["covered"] for n in compare.LABELS] != [37, 34, 19, 4, 4]
        or payload["matched"]["C"] != [5, 19, 1, 38]
        or payload["summary"]["orig"]["C"]["match"] != 7
    ):
        raise ValueError("C 组基线不一致")
    if not check:
        note = "F 组前 300 步为单卡训练。第 301 步起重建 AdamW，使用三卡同步数据并行。样本计划和学习率进度不变，优化器历史和随机状态已重置。"
        text = text.replace("\n\n", "\n\n" + note + "\n\n", 1)
        payload["training_note"] = note
        for suffix, value in [("json", json.dumps(payload, ensure_ascii=False, indent=2)), ("md", text)]:
            out = compare.RUN / ("comparison." + suffix)
            tmp = out.with_suffix(".tmp")
            tmp.write_text(value, encoding="utf-8")
            tmp.replace(out)
    print(text)


if __name__ == "__main__":
    publish(sys.argv[1:] == ["--check"])
