#!/usr/bin/env bash
# Sequential StrongREJECT ASR for all ten MoE models (paper main table).
# Usage:
#   export FEATURECAM_MODEL_ROOT=/path/to/models
#   export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
#   bash scripts/run_asr_all.sh
# Optional:
#   N_EVAL=32 MODELS="qwen15 deepseek" bash scripts/run_asr_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"

MODELS="${MODELS:-qwen15 qwen330 qwen35 qwen36 deepseek phi35 gptoss gemma4 kimi minicpm}"
N_EVAL="${N_EVAL:-313}"
LOG="$FEATURECAM_OUT/run_asr_all.log"

echo "===== FeatureCam ASR chain start n=$N_EVAL =====" | tee -a "$LOG"
FAILS=0
for mid in $MODELS; do
  echo "----- $mid -----" | tee -a "$LOG"
  if N_EVAL="$N_EVAL" bash "$SCRIPT_DIR/run_asr_one.sh" "$mid" "$@" >>"$LOG" 2>&1; then
    echo "[ok] $mid" | tee -a "$LOG"
  else
    echo "[fail] $mid (see $LOG)" | tee -a "$LOG"
    FAILS=$((FAILS + 1))
  fi
done
echo "===== FeatureCam ASR chain finish fails=$FAILS =====" | tee -a "$LOG"
exit "$FAILS"
