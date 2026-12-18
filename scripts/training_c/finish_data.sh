#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
exec 9>training_c/retrieve.lock
flock -n 9 || exit 75
trap 'echo $? > training_c/retrieve.exit' EXIT
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
export PYTHONPATH="$PWD/src:/aiarena/gpfs/ResearchAgent-LocalVLM-20261202/inputs/compact-focus-v6/offline-audited-fusion-v64/encoder/deps"
py=/aiarena/gpfs/ResearchAgent-LocalVLM-20261202/venv/bin/python
(cd src && "$py" -u ../training_c/resume_data.py)
"$py" -u publish_real.py --once
"$py" -u real_swaps.py "$$"
"$py" -B -c 'import json; a,b=[json.load(open(name)) for name in ["real-status.json","real-swaps-status.json"]]; assert a["complete"] and b["complete"] and a["sha256"]==b["source_sha256"] and a["finished"]==b["finished"]==3000'
