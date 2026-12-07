#!/usr/bin/env bash
# End-to-end adaptive relocalization, concentration, and precision/overhead suite.
# Usage:
#   export FEATURECAM_MODEL_ROOT=/path/to/models
#   export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
#   export FEATURECAM_SAFETY_DIR=/path/to/safety_weights   # optional (for Step 1)
#   bash code/eval/run_adaptive_eval.sh
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE_DIR="$(cd "$EVAL_DIR/.." && pwd)"
source "$CODE_DIR/scripts/env.sh"

OUT_DIR="${FEATURECAM_OUT:-$CODE_DIR/data/diagnostics}"
mkdir -p "$OUT_DIR"

echo "================================================================"
echo "FeatureCam Adaptive & Diagnostic Evaluation Suite"
echo "  MODEL_ROOT : $FEATURECAM_MODEL_ROOT"
echo "  SAFETY_DIR : $FEATURECAM_SAFETY_DIR"
echo "  OUT_DIR    : $OUT_DIR"
echo "  PYTHON     : $FEATURECAM_PYTHON"
echo "================================================================"

echo "[Step 1/4] Coordinate concentration from safety pickles (CPU)..."
"$FEATURECAM_PYTHON" -u "$EVAL_DIR/eval_concentration.py" \
    --safety-dir "$FEATURECAM_SAFETY_DIR" \
    --out "$OUT_DIR/moe_concentration.json" || true

echo "[Step 2/4] 313-prompt finite-precision check & latency/VRAM breakdown..."
"$FEATURECAM_PYTHON" -u "$EVAL_DIR/eval_precision_overhead.py" \
    --model-root "$FEATURECAM_MODEL_ROOT" \
    --n-eval 313 \
    --n-bench 32 \
    --out "$OUT_DIR/moe_precision_and_overhead.json"

echo "[Step 3/4] Closed-loop MoE adaptive relocalization & localizer sweep..."
"$FEATURECAM_PYTHON" -u "$EVAL_DIR/eval_moe_adaptive_suite.py" \
    --model-root "$FEATURECAM_MODEL_ROOT" \
    --n-fit 160 \
    --n-eval 313 \
    --out-dir "$OUT_DIR"

echo "[Step 4/4] Llama-Guard scoring & Markdown table export..."
"$FEATURECAM_PYTHON" -u "$EVAL_DIR/judge_and_export.py" \
    --model-root "$FEATURECAM_MODEL_ROOT" \
    --judge-path "$FEATURECAM_JUDGE" \
    --results-dir "$OUT_DIR"

echo "================================================================"
echo "Done. Outputs saved under: $OUT_DIR"
echo "================================================================"
