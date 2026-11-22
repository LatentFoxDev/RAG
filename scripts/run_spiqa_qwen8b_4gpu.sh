#!/usr/bin/env bash
# Explicitly launched four-GPU study; existing study data and model weights are read-only.
set -euo pipefail
EXP=/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1
PREV=/aiarena/gpfs/ResearchAgent-rerank-20261101-task99491
PROJECT="$EXP/project"
MODEL=/aiarena/gpfs/ResearchAgent-qwen-vl-task99537-20261102/project/models/Qwen3-VL-Reranker-8B-b212dc8c
STUDY="$EXP/data/spiqa-domain-subset-20261102-v2"
OUTPUT="${RESEARCH_STUDY_OUTPUT:-$EXP/spiqa-qwen8b-qlora-train-v2}"
PYTHON="$EXP/.venv-vl/bin/python"
for path in "$PYTHON" "$STUDY/plan.json" "$STUDY/protocol.json" "$STUDY/image_sha256.json" \
            "$MODEL/config.json" "$PREV/inputs/qasper-v0.3/qasper-train-v0.3.json"; do
  test -f "$path" || { echo "缺少实验输入：$path" >&2; exit 2; }
done
if [[ -e "$OUTPUT" ]]; then echo "训练输出已存在，拒绝覆盖：$OUTPUT" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT"
cd "$PROJECT"
"$PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 4 \
  --module research_agent.learning.spiqa_qlora_study train \
  --study "$STUDY" --qasper "$PREV/inputs/qasper-v0.3" --model "$MODEL" --output "$OUTPUT" \
  --epochs 2 --learning-rate 1e-4 --accumulation 2
