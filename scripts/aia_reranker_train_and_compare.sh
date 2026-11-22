#!/usr/bin/env bash
# Only run this script from an AIArena *training* task when the user is ready.
# The debugging task must not invoke it. Defaults to four GPUs; no network access.
set -euo pipefail

RERANK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PROJECT="$RERANK_ROOT/project"
PYTHON="$RERANK_ROOT/.venv/bin/python"
DATA="$RERANK_ROOT/inputs/trec-training-data-v2/examples.jsonl"
MODEL="$RERANK_ROOT/models/bge-reranker-v2-m3-953dc6f6"
RUN_ID="${RERANK_RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ ! "$RUN_ID" =~ ^[A-Za-z0-9_-]+$ ]]; then
  echo "RERANK_RUN_ID 只能包含字母、数字、下划线和短横线" >&2
  exit 2
fi
for path in "$RERANK_ROOT/artifacts/base-$RUN_ID" "$RERANK_ROOT/artifacts/train-$RUN_ID" \
            "$RERANK_ROOT/artifacts/tuned-$RUN_ID" "$RERANK_ROOT/artifacts/compare-$RUN_ID" \
            "$RERANK_ROOT/artifacts/holdout-$RUN_ID"; do
  if [[ -e "$path" ]]; then
    echo "输出已存在，拒绝覆盖：$path" >&2
    exit 2
  fi
done
test -x "$PYTHON"
test -f "$DATA"
test -f "$MODEL/model.safetensors"
printf '%s  %s\n' 'b9abe2d606e6927646baf5320b43d1e51f1016469ea1223a680237a25619d8af' "$DATA" | sha256sum -c -
printf '%s  %s\n' 'd9e3e081faff1eefb84019509b2f5558fd74c1a05a2c7db22f74174fcedb5286' "$MODEL/model.safetensors" | sha256sum -c -
GPU_COUNT="${RERANK_GPU_COUNT:-4}"
if [[ ! "$GPU_COUNT" =~ ^[1-4]$ ]]; then
  echo "RERANK_GPU_COUNT 必须为 1 至 4" >&2
  exit 2
fi
if [[ -n "${RERANK_GPU_LIST:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$RERANK_GPU_LIST"
elif [[ -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="0,1,2,3"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PROJECT" OMP_NUM_THREADS=2
cd "$PROJECT"
"$PYTHON" -c 'import sys,torch; n=int(sys.argv[1]); available=torch.cuda.device_count(); print("需要 GPU:",n,"实际可见:",available); sys.exit(0 if torch.cuda.is_available() and available>=n else 2)' "$GPU_COUNT"
echo "实验编号：$RUN_ID；使用 $GPU_COUNT 张 GPU，可见设备：$CUDA_VISIBLE_DEVICES"
"$PYTHON" -c 'import sys; from pathlib import Path; from research_agent.learning.qasper_final_holdout import verify_frozen_manifest; m=verify_frozen_manifest(*(Path(x) for x in sys.argv[1:])); print("保留论文身份检查通过：",len(m["paper_ids"]))' \
  "$RERANK_ROOT/inputs/qasper-v0.3" "$RERANK_ROOT/inputs/qasper-holdout-protocol-v1/manifest.json" "$RERANK_ROOT/inputs/qasper-prior-test-audit-v1.json"

COMMON=(
  --bundle "$RERANK_ROOT/inputs/qasper-diagnostic-dev"
  --dataset-dir "$RERANK_ROOT/inputs/qasper-v0.3"
  --reference "$RERANK_ROOT/inputs/qasper-minilm-reference"
  --tokenizer-json "$RERANK_ROOT/models/multilingual-minilm-e8f8c211/tokenizer.json"
  --device cuda --batch-size 2 --max-length 512
)
LAUNCH=("$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$GPU_COUNT" --module)
"${LAUNCH[@]}" research_agent.learning.qasper_hybrid_ce_study "${COMMON[@]}" \
  --model-path "$MODEL" --output "$RERANK_ROOT/artifacts/base-$RUN_ID"
"${LAUNCH[@]}" research_agent.learning.cross_encoder_epoch_study \
  --data "$DATA" --model "$MODEL" --output "$RERANK_ROOT/artifacts/train-$RUN_ID" \
  --bundle "$RERANK_ROOT/inputs/qasper-diagnostic-dev" \
  --dataset-dir "$RERANK_ROOT/inputs/qasper-v0.3" \
  --reference "$RERANK_ROOT/inputs/qasper-minilm-reference" \
  --tokenizer-json "$RERANK_ROOT/models/multilingual-minilm-e8f8c211/tokenizer.json" \
  --baseline "$RERANK_ROOT/artifacts/base-$RUN_ID" \
  --epochs 3 --patience 2 --batch-size 2 --max-length 512 --learning-rate 2e-5 --seed 42
"${LAUNCH[@]}" research_agent.learning.qasper_hybrid_ce_study "${COMMON[@]}" \
  --model-path "$RERANK_ROOT/artifacts/train-$RUN_ID/model" --output "$RERANK_ROOT/artifacts/tuned-$RUN_ID"
"$PYTHON" -m research_agent.learning.verify_epoch_study \
  --training-report "$RERANK_ROOT/artifacts/train-$RUN_ID/training_report.json" \
  --evaluation "$RERANK_ROOT/artifacts/tuned-$RUN_ID"
"$PYTHON" -m research_agent.learning.qasper_compare_checkpoints \
  --base "$RERANK_ROOT/artifacts/base-$RUN_ID" --tuned "$RERANK_ROOT/artifacts/tuned-$RUN_ID" \
  --output "$RERANK_ROOT/artifacts/compare-$RUN_ID"
"${LAUNCH[@]}" research_agent.learning.qasper_final_holdout \
  --dataset-dir "$RERANK_ROOT/inputs/qasper-v0.3" \
  --manifest "$RERANK_ROOT/inputs/qasper-holdout-protocol-v1/manifest.json" \
  --audit "$RERANK_ROOT/inputs/qasper-prior-test-audit-v1.json" \
  --training-report "$RERANK_ROOT/artifacts/train-$RUN_ID/training_report.json" \
  --baseline-model "$MODEL" --embedding-model "$RERANK_ROOT/models/multilingual-minilm-e8f8c211" \
  --tokenizer-json "$RERANK_ROOT/models/multilingual-minilm-e8f8c211/tokenizer.json" \
  --reference "$RERANK_ROOT/inputs/qasper-minilm-reference" \
  --output "$RERANK_ROOT/artifacts/holdout-$RUN_ID" --batch-size 2 --embedding-batch-size 32
echo "完成；开发集对照：$RERANK_ROOT/artifacts/compare-$RUN_ID/comparison.json"
echo "排除已知历史测试论文后的保留集：$RERANK_ROOT/artifacts/holdout-$RUN_ID/summary.json"
