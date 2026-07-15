#!/usr/bin/env bash
# Route-A matrix on AutoDL: hss / gpuonly / fiddler / pdscope
# Usage:
#   export MODEL=/path/to/DeepSeek-V2-Lite-Chat
#   export GGUF=/path/to/DeepSeek-V2-Lite-Chat-GGUF
#   bash scripts/run_route_a_matrix.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

MODEL="${MODEL:?set MODEL to HF config/tokenizer dir}"
GGUF="${GGUF:?set GGUF to directory containing .gguf}"
OPT="${OPT:-ktransformers/optimize/optimize_rules/DeepSeek-V2-Lite-Chat.yaml}"
PROFILE="${PROFILE:-ktransformers/benchmark/profiles/hybrimoe_default.json}"
CACHE="${CACHE:-16}"
PREFETCH="${PREFETCH:-4}"
INPUT_LEN="${INPUT_LEN:-1024}"
OUTPUT_TOKENS="${OUTPUT_TOKENS:-128}"
DATASET="${DATASET:-}"
TS="$(date +%Y%m%d_%H%M%S)"

echo "[route-a] unit tests"
python scripts/test_scheduling_unit.py

SCHEDULERS=(hss gpuonly fiddler pdscope)
for s in "${SCHEDULERS[@]}"; do
  LOG="logs/route_a_${TS}_${s}.jsonl"
  OUT="logs/route_a_${TS}_${s}.log"
  echo "[route-a] scheduler=$s -> $OUT"
  EXTRA=()
  if [[ -n "$DATASET" ]]; then
    EXTRA+=(--dataset "$DATASET")
  fi
  python scripts/bench_dsv2_1024.py \
    --model_path "$MODEL" \
    --gguf_path "$GGUF" \
    --optimize_config_path "$OPT" \
    --cache_size "$CACHE" \
    --prefetch_size "$PREFETCH" \
    --input_len "$INPUT_LEN" \
    --output_tokens "$OUTPUT_TOKENS" \
    --scheduler "$s" \
    --latency_profile "$PROFILE" \
    --warmup 1 --runs 1 \
    --record-expert-schedule \
    --expert-schedule-log "$LOG" \
    "${EXTRA[@]}" \
    2>&1 | tee "$OUT"
  python scripts/analyze_schedule.py "$LOG" --summary | tee -a "$OUT"
done

echo "[route-a] done. Fill docs/实验记录.md from logs/route_a_${TS}_*.log"
