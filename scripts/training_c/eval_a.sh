#!/usr/bin/env bash
source "$(dirname "$0")/env.sh"
exec 8>training_c/eval_a.lock
flock -n 8 || exit 75
trap 'echo $? > training_c/eval_a.exit' EXIT
"$py" -u -c 'import runpy,torch; torch.cuda.set_per_process_memory_fraction(0.46); runpy.run_module("scripts.train_local_vlm",run_name="__main__")' eval \
 --base "$base" --device cuda:0 --fast-gdn --prompt-profile concise --image-position first \
 --max-image-pixels 458752 --max-new-tokens 320 --data "$hold" --out training_c/A
"$py" -c 'import json; from pathlib import Path; p=Path("training_c/A"); assert json.loads((p/"run-config.json").read_text())["adapter"] is None and len((p/"predictions.jsonl").read_text().splitlines())==60 and (p/"metrics.json").exists()'
