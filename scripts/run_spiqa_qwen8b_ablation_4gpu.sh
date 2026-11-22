#!/usr/bin/env bash
# Run only after the four-GPU SPIQA training study has completed. Never overwrites results.
set -euo pipefail
EXP=/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1
PREV=/aiarena/gpfs/ResearchAgent-rerank-20261101-task99491
PROJECT="$EXP/project"
PYTHON="$EXP/.venv-vl/bin/python"
STUDY="$EXP/data/spiqa-domain-subset-20261102-v2"
TRAINING="$EXP/spiqa-qwen8b-qlora-train-v2"
PILOT="$EXP/spiqa-qwen8b-qlora-train-v1"
PILOT_DATA="$EXP/data/spiqa-domain-subset-20261102-v1"
MODEL=/aiarena/gpfs/ResearchAgent-qwen-vl-task99537-20261102/project/models/Qwen3-VL-Reranker-8B-b212dc8c
OUTPUT="${RESEARCH_STUDY_OUTPUT:-$EXP/spiqa-qwen8b-ablation-v2}"
SELECTION="${RESEARCH_STUDY_SELECTION:-$EXP/spiqa-validation-selection-v1.json}"
QASPER="$PREV/inputs/qasper-v0.3"
test -f "$TRAINING/training_report.json"
test -f "$PILOT/training_report.json"
if [[ -e "$OUTPUT" ]]; then echo "消融实验输出已存在，拒绝覆盖" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PROJECT"
cd "$PROJECT"
ADAPTER=$("$PYTHON" -c 'import json,sys; from pathlib import Path; print(json.loads((Path(sys.argv[1])/"training_report.json").read_text())["best_adapter"])' "$TRAINING")
PILOT_ADAPTER=$("$PYTHON" -c 'import json,sys; from pathlib import Path; print(json.loads((Path(sys.argv[1])/"training_report.json").read_text())["best_adapter"])' "$PILOT")
test -f "$ADAPTER/adapter_model.safetensors"
test -f "$PILOT_ADAPTER/adapter_model.safetensors"
"$PYTHON" -m research_agent.learning.spiqa_select_study --pilot "$PILOT" --expanded "$TRAINING" \
  --pilot-data "$PILOT_DATA" --expanded-data "$STUDY" --output "$SELECTION"
mkdir "$OUTPUT"
LAUNCH=("$PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 4 --module)
COMMON=(--study "$STUDY" --qasper "$QASPER" --model "$MODEL")

echo "验证加载后的适配器能够复现训练时的验证结果"
"${LAUNCH[@]}" research_agent.learning.spiqa_qlora_study evaluate "${COMMON[@]}" \
  --split val --modality both --quantized --adapter "$ADAPTER" --output "$OUTPUT/validation-reloaded"
"$PYTHON" -m research_agent.learning.spiqa_verify_adapter --training "$TRAINING" \
  --evaluation "$OUTPUT/validation-reloaded" --output "$OUTPUT/adapter-reload-audit.json"

"$PYTHON" -m research_agent.learning.spiqa_compare baseline --study "$STUDY" --qasper "$QASPER" \
  --split test --output "$OUTPUT/test-bm25"

evaluate() {
  local name="$1" modality="$2" precision="$3" adapter="$4"
  local extra=()
  if [[ "$precision" == q4 ]]; then extra+=(--quantized); fi
  if [[ "$adapter" == tuned ]]; then extra+=(--adapter "$ADAPTER"); fi
  if [[ "$adapter" == pilot ]]; then extra+=(--adapter "$PILOT_ADAPTER"); fi
  echo "开始 SPIQA 固定测试候选：$name"
  "${LAUNCH[@]}" research_agent.learning.spiqa_qlora_study evaluate "${COMMON[@]}" \
    --split test --modality "$modality" "${extra[@]}" --output "$OUTPUT/$name"
}

evaluate test-base-bf16-both both bf16 base
evaluate test-base-q4-both both q4 base
evaluate test-tuned-q4-both both q4 tuned
evaluate test-tuned-bf16-both both bf16 tuned
evaluate test-pilot-q4-both both q4 pilot
evaluate test-pilot-bf16-both both bf16 pilot
evaluate test-base-bf16-image image bf16 base
evaluate test-base-bf16-caption caption bf16 base
evaluate test-tuned-bf16-image image bf16 tuned
evaluate test-tuned-bf16-caption caption bf16 tuned
evaluate test-pilot-bf16-image image bf16 pilot
evaluate test-pilot-bf16-caption caption bf16 pilot

compare() {
  local before="$1" after="$2" name="$3"
  "$PYTHON" -m research_agent.learning.spiqa_compare compare --before "$OUTPUT/$before" \
    --after "$OUTPUT/$after" --output "$OUTPUT/$name"
}
compare test-bm25 test-base-bf16-both compare-bm25-pretrained
compare test-base-bf16-both test-base-q4-both compare-quantization
compare test-base-q4-both test-tuned-q4-both compare-qlora-quantized
compare test-base-bf16-both test-tuned-bf16-both compare-qlora-bf16
compare test-base-q4-both test-pilot-q4-both compare-pilot-quantized
compare test-base-bf16-both test-pilot-bf16-both compare-pilot-bf16
compare test-pilot-q4-both test-tuned-q4-both compare-pilot-expanded-quantized
compare test-base-bf16-image test-base-bf16-both compare-pretrained-add-caption
compare test-base-bf16-caption test-base-bf16-both compare-pretrained-add-image
compare test-tuned-bf16-image test-tuned-bf16-both compare-tuned-add-caption
compare test-tuned-bf16-caption test-tuned-bf16-both compare-tuned-add-image
compare test-pilot-bf16-image test-pilot-bf16-both compare-pilot-add-caption
compare test-pilot-bf16-caption test-pilot-bf16-both compare-pilot-add-image
echo "SPIQA 多模态重排对照与消融完成。"
