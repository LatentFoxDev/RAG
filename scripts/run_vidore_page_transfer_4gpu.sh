#!/usr/bin/env bash
# Exploratory transfer only: previously examined pages, not a clean held-out study.
set -euo pipefail
EXP=/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1
PROJECT="$EXP/project"
PYTHON="$EXP/.venv-vl/bin/python"
MODEL=/aiarena/gpfs/ResearchAgent-qwen-vl-task99537-20261102/project/models/Qwen3-VL-Reranker-8B-b212dc8c
TRAINING="$EXP/spiqa-qwen8b-qlora-train-v2"
SELECTION="${RESEARCH_STUDY_SELECTION:-$EXP/spiqa-validation-selection-v1.json}"
STUDY="$EXP/data/vidore-page-transfer-20261102-v1"
OUTPUT="${RESEARCH_STUDY_OUTPUT:-$EXP/vidore-page-qwen8b-transfer-v1}"
test -f "$TRAINING/training_report.json"
test -f "$SELECTION"
test -f "$STUDY/plan.json"
if [[ -e "$OUTPUT" ]]; then echo "页面迁移实验输出已存在，拒绝覆盖" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT"
cd "$PROJECT"
ADAPTER=$("$PYTHON" -c 'import json,sys; from pathlib import Path; choices=json.loads(Path(sys.argv[1]).read_text())["choices"]; print(max(choices[1:],key=lambda item:item["ndcg_at_5"])["adapter"])' "$SELECTION")
test -f "$ADAPTER/adapter_model.safetensors"
mkdir "$OUTPUT"
"$PYTHON" -m research_agent.learning.vidore_page_transfer baseline --study "$STUDY" --output "$OUTPUT/rrf"
LAUNCH=("$PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 4 --module)
"${LAUNCH[@]}" research_agent.learning.vidore_page_transfer evaluate \
  --study "$STUDY" --model "$MODEL" --output "$OUTPUT/pretrained"
"${LAUNCH[@]}" research_agent.learning.vidore_page_transfer evaluate \
  --study "$STUDY" --model "$MODEL" --adapter "$ADAPTER" --output "$OUTPUT/tuned"
"$PYTHON" -m research_agent.learning.vidore_page_transfer compare --before "$OUTPUT/rrf" \
  --after "$OUTPUT/pretrained" --output "$OUTPUT/compare-rrf-pretrained"
"$PYTHON" -m research_agent.learning.vidore_page_transfer compare --before "$OUTPUT/pretrained" \
  --after "$OUTPUT/tuned" --output "$OUTPUT/compare-pretrained-tuned"
echo "ViDoRe 整页探索对照完成。"
