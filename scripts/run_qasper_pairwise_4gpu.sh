#!/usr/bin/env bash
# Matched continuation study: independent outputs, unchanged previous weights/data.
set -euo pipefail
EXP_ROOT=/aiarena/gpfs/ResearchAgent-QASPER-TEXT-PAIR-20261102-v1
PROJECT="$EXP_ROOT/project"
PRIOR=/aiarena/gpfs/ResearchAgent-QASPER-SPIQA-20261102-v1
PREV=/aiarena/gpfs/ResearchAgent-rerank-20261101-task99491
PYTHON="$PREV/.venv/bin/python"
MODEL="$PRIOR/qasper-domain-runs-v1/train-random/model"
BASE="$PRIOR/qasper-domain-runs-v1/eval-random"
RANDOM_PAIRS="$PRIOR/project/artifacts/qasper-domain-train-20261102-v1/random.jsonl"
MIXED="$PROJECT/artifacts/qasper-paired-negatives-20261102-v2/mixed.jsonl"
BUNDLE="$PREV/inputs/qasper-diagnostic-dev"
DATA="$PREV/inputs/qasper-v0.3"
REF="$PREV/inputs/qasper-minilm-reference"
TOKENIZER="$PREV/models/multilingual-minilm-e8f8c211/tokenizer.json"
OUTPUT="$EXP_ROOT/runs-v1"
for path in "$PYTHON" "$MODEL/model.safetensors" "$BASE/summary.json" "$RANDOM_PAIRS" "$MIXED" \
            "$BUNDLE/summary.json" "$DATA/qasper-dev-v0.3.json" "$TOKENIZER"; do
  test -f "$path" || { echo "缺少实验输入：$path" >&2; exit 2; }
done
if [[ -e "$OUTPUT" ]]; then echo "输出已存在，拒绝覆盖：$OUTPUT" >&2; exit 2; fi
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 PYTHONPATH="$PROJECT"
cd "$PROJECT"
"$PYTHON" -c 'import torch; assert torch.cuda.device_count()==4; print("free GPU GiB:",[round(torch.cuda.mem_get_info(i)[0]/1024**3,2) for i in range(4)]); assert all(torch.cuda.mem_get_info(i)[0]>18*1024**3 for i in range(4))'
mkdir "$OUTPUT"
LAUNCH=("$PYTHON" -u -m torch.distributed.run --standalone --nproc_per_node 4 --module)
COMMON=(--bundle "$BUNDLE" --dataset-dir "$DATA" --reference "$REF" --tokenizer-json "$TOKENIZER")
for name in random_bce random_ranknet mixed_bce; do
  case "$name" in
    random_bce) data="$RANDOM_PAIRS"; objective=paired_bce ;;
    random_ranknet) data="$RANDOM_PAIRS"; objective=ranknet ;;
    mixed_bce) data="$MIXED"; objective=paired_bce ;;
  esac
  echo "开始匹配继续微调：$name"
  "${LAUNCH[@]}" research_agent.learning.qasper_pairwise_study \
    --data "$data" --model "$MODEL" --output "$OUTPUT/train-$name" "${COMMON[@]}" --baseline "$BASE" \
    --objective "$objective" --epochs 2 --pair-batch-size 1 --eval-batch-size 2 --max-length 512 \
    --learning-rate 5e-6 --seed 42
  "${LAUNCH[@]}" research_agent.learning.qasper_hybrid_ce_study \
    "${COMMON[@]}" --model-path "$OUTPUT/train-$name/model" --output "$OUTPUT/eval-$name" \
    --device cuda --batch-size 2 --max-length 512
  "$PYTHON" -m research_agent.learning.verify_epoch_study \
    --training-report "$OUTPUT/train-$name/training_report.json" --evaluation "$OUTPUT/eval-$name"
  "$PYTHON" -m research_agent.learning.qasper_compare_checkpoints --base "$BASE" \
    --tuned "$OUTPUT/eval-$name" --output "$OUTPUT/compare-start-$name"
done
"$PYTHON" -m research_agent.learning.qasper_pairwise_select --baseline "$BASE" --runs "$OUTPUT" \
  --mixed-manifest "$PROJECT/artifacts/qasper-paired-negatives-20261102-v2/manifest.json" \
  --output "$OUTPUT/frozen-selection.json"
echo "匹配继续微调、逐轮开发集验证及选择冻结完成。"
