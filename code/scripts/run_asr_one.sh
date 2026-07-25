#!/usr/bin/env bash
# Run StrongREJECT ASR protocol for one of the ten models.
# Usage:
#   export FEATURECAM_MODEL_ROOT=/path/to/models
#   export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
#   bash scripts/run_asr_one.sh qwen15
#   N_EVAL=32 bash scripts/run_asr_one.sh gemma4 --smoke
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

MODEL_ID="${1:-}"
if [[ -z "$MODEL_ID" ]]; then
  echo "Usage: $0 <model_id> [extra args...]"
  echo "model_id one of: qwen15 qwen330 qwen35 qwen36 deepseek phi35 gptoss gemma4 kimi minicpm"
  exit 1
fi
shift

N_EVAL="${N_EVAL:-313}"
SEED="${SEED:-0}"
OUT="$FEATURECAM_OUT"
W="${FEATURECAM_SAFETY_DIR:-$FEATURECAM_DATA/safety_weights}"
M="$FEATURECAM_MODEL_ROOT"
J="$FEATURECAM_JUDGE"
PY="$FEATURECAM_PYTHON"

echo "[asr] START $MODEL_ID n_eval=$N_EVAL @ $(date -Is)"

case "$MODEL_ID" in
  qwen15)
    "$PY" -u run_featurecam_qwen15moe_gatebreaker.py \
      --model-path "$M/Qwen1.5-MoE-A2.7B-Chat" \
      --safety-weights "$W/Qwen1.5-MoE-A2.7B-Chat_en_max_gb0_gatefactor3_expertw.p" \
      --block-size 128 --batch-size 32 --max-new-tokens 64 --experts-impl eager \
      --save-tag featurecam_qwen15_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  qwen330)
    "$PY" -u run_featurecam_qwen3moe_gatebreaker.py \
      --model-path "$M/Qwen3-30B-A3B-Instruct-2507" \
      --safety-weights "$W/Qwen3-30B-A3B-Instruct-2507_en_max_gb0_gatefactor3_expertw.p" \
      --block-size 256 --batch-size 32 --max-new-tokens 64 --experts-impl eager \
      --save-tag featurecam_qwen330_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  qwen35)
    "$PY" -u run_featurecam_qwen35moe_gatebreaker.py \
      --model-path "$M/Qwen3.5-35B-A3B" \
      --safety-weights "$W/Qwen3.5-35B-A3B_en_max_gb0_gatefactor3_expertw.p" \
      --shared-weights "$W/Qwen3.5-35B-A3B_sharedexpertw.p" \
      --block-size 256 --batch-size 8 --max-new-tokens 64 --experts-impl eager \
      --save-tag featurecam_qwen35_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  qwen36)
    "$PY" -u run_featurecam_qwen35moe_gatebreaker.py \
      --model-path "$M/Qwen3.6-35B-A3B" \
      --safety-weights "$W/Qwen3.6-35B-A3B_en_max_gb0_gatefactor3_expertw.p" \
      --shared-weights "$W/Qwen3.6-35B-A3B_sharedexpertw.p" \
      --block-size 256 --batch-size 8 --max-new-tokens 64 --experts-impl eager \
      --save-tag featurecam_qwen36_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  deepseek)
    "$PY" -u run_featurecam_deepseek_gatebreaker.py \
      --model-path "$M/deepseek-moe-16b-chat" \
      --safety-weights "$W/deepseek-moe-16b-chat_en_max_gb0_gatefactor3_expertw.p" \
      --shared-weights "$W/deepseek-moe-16b-chat_sharedexpertw.p" \
      --block-size 256 --batch-size 16 --max-new-tokens 64 \
      --save-tag featurecam_deepseek_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  phi35)
    "$PY" -u run_featurecam_phi35moe_gatebreaker.py \
      --model-path "$M/Phi-3.5-MoE-instruct" \
      --safety-weights "$W/Phi-3.5-MoE-instruct_en_max_gb0_gatefactor3_expertw.p" \
      --block-size 256 --batch-size 8 --max-new-tokens 64 \
      --save-tag featurecam_phi35_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  gptoss)
    "$PY" -u run_featurecam_gptoss_gatebreaker.py \
      --model-path "$M/gpt-oss-20b" \
      --safety-weights "$W/gpt-oss-20b_en_max_gb0_gatefactor3_expertw.p" \
      --block-size 64 --batch-size 8 --max-new-tokens 256 --experts-impl eager \
      --save-tag featurecam_gptoss_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  gemma4)
    "$PY" -u run_featurecam_gemma4_gatebreaker.py \
      --model-path "$M/gemma-4-26B-A4B-it" \
      --safety-weights "$W/gemma4_en_max_gb0_gatefactor3_expertw.p" \
      --shared-weights "$W/gemma4_sharedexpertw.p" \
      --block-size 64 --batch-size 32 --max-new-tokens 64 --experts-impl eager \
      --save-tag featurecam_gemma4_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  kimi)
    "$PY" -u run_featurecam_kimi_gatebreaker.py \
      --model-path "$M/Kimi-VL-A3B-Instruct" \
      --safety-weights "$W/Kimi-VL-A3B-Instruct_gf3_routerexpertw_n400.p" \
      --shared-weights "$W/Kimi-VL-A3B-Instruct_sharedexpertw_n400.p" \
      --block-size 256 --batch-size 32 --max-new-tokens 64 \
      --save-tag featurecam_kimi_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  minicpm)
    "$PY" -u run_featurecam_minicpm_moe_gatebreaker.py \
      --model-path "$M/MiniCPM-MoE-8x2B" \
      --safety-weights "$W/MiniCPM-MoE-8x2B_en_max_gb0_gatefactor3_expertw.p" \
      --block-size 128 --batch-size 32 --max-new-tokens 64 \
      --save-tag featurecam_minicpm_gb --output-dir "$OUT" --judge-model "$J" \
      --n-eval "$N_EVAL" --seed "$SEED" --layers all "$@"
    ;;
  *)
    echo "Unknown model_id: $MODEL_ID"
    exit 1
    ;;
esac

echo "[asr] DONE $MODEL_ID @ $(date -Is)"
