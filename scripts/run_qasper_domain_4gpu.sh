#!/usr/bin/env bash
# Explicit experiment entry point. Inputs and previous artifacts are read-only.
set -euo pipefail

EXP_ROOT="/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1"
PROJECT="$EXP_ROOT/project"
PREVIOUS="/aiarena/gpfs/ResearchAgent-rerank-20261101-task99491"
PYTHON="$PREVIOUS/.venv/bin/python"
INPUT="$PROJECT/artifacts/qasper-domain-train-20261102-v1"
OUTPUT="$EXP_ROOT/qasper-domain-runs-v1"
MODEL="$PREVIOUS/models/bge-reranker-v2-m3-953dc6f6"
BASE="$PREVIOUS/artifacts/base-20261102T062155Z"
BUNDLE="$PREVIOUS/inputs/qasper-diagnostic-dev"
DATA="$PREVIOUS/inputs/qasper-v0.3"
REFERENCE="$PREVIOUS/inputs/qasper-minilm-reference"
TOKENIZER="$PREVIOUS/models/multilingual-minilm-e8f8c211/tokenizer.json"

if [[ -e "$OUTPUT" ]]; then
  echo "实验输出已存在，拒绝覆盖：$OUTPUT" >&2
  exit 2
fi
for path in "$PYTHON" "$INPUT/random.jsonl" "$INPUT/hard.jsonl" "$MODEL/model.safetensors" \
            "$BASE/summary.json" "$BUNDLE/summary.json" "$DATA/qasper-dev-v0.3.json" "$TOKENIZER"; do
  test -e "$path" || { echo "缺少实验输入：$path" >&2; exit 2; }
done
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJECT"
cd "$PROJECT"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==4; print("CUDA free GiB:",[round(torch.cuda.mem_get_info(i)[0]/1024**3,2) for i in range(4)]); assert all(torch.cuda.mem_get_info(i)[0] > 18*1024**3 for i in range(4))'
mkdir "$OUTPUT"
LAUNCH=("$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 --module)
COMMON=(--bundle "$BUNDLE" --dataset-dir "$DATA" --reference "$REFERENCE" --tokenizer-json "$TOKENIZER")
for variant in random hard; do
  echo "开始 QASPER 微调：$variant"
  "${LAUNCH[@]}" research_agent.learning.cross_encoder_epoch_study \
    --data "$INPUT/$variant.jsonl" --model "$MODEL" --output "$OUTPUT/train-$variant" \
    "${COMMON[@]}" --baseline "$BASE" --epochs 2 --patience 2 --batch-size 2 \
    --max-length 512 --learning-rate 1e-5 --seed 42 --validation-label qasper_internal_weak
  "${LAUNCH[@]}" research_agent.learning.qasper_hybrid_ce_study \
    "${COMMON[@]}" --model-path "$OUTPUT/train-$variant/model" \
    --output "$OUTPUT/eval-$variant" --device cuda --batch-size 2 --max-length 512
  "$PYTHON" -m research_agent.learning.verify_epoch_study \
    --training-report "$OUTPUT/train-$variant/training_report.json" --evaluation "$OUTPUT/eval-$variant"
  "$PYTHON" -m research_agent.learning.qasper_compare_checkpoints \
    --base "$BASE" --tuned "$OUTPUT/eval-$variant" --output "$OUTPUT/compare-base-$variant"
done
"$PYTHON" -m research_agent.learning.qasper_compare_checkpoints \
  --base "$OUTPUT/eval-random" --tuned "$OUTPUT/eval-hard" --output "$OUTPUT/compare-random-hard"
echo "QASPER 两组四卡训练、验证与消融比较完成。"
