set -euo pipefail
cd "$(dirname "$0")/.."
src="$PWD/../qwen35-2b-audited1004-20261208/source"
py=/aiarena/gpfs/ResearchAgent-LocalVLM-20261202/venv/bin/python
base="$PWD/../../models/qwen35-2b"
export PYTHONPATH="$src" CUDA_VISIBLE_DEVICES=0 TRITON_CACHE_DIR="$PWD/training_c/triton" OMP_NUM_THREADS=3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True;
hold="$PWD/../qwen35-2b-19000-task103487/anchors/evaluation/samples.jsonl"
echo "88da5bd0e3a1b4d8da2b9325445b3e0d985af4bf7d7a235a9ac48535b8596690  $src/scripts/train_local_vlm.py" | sha256sum -c -
echo "abb3b21b86fb7e03056c8fa2b04a6c1056d906556021db077df7963e0f9aeff3  $hold" | sha256sum -c -
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export BASE="$base" HOLD="$hold"
