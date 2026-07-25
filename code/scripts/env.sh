#!/usr/bin/env bash
# Source this file before running experiments.
# Example:
#   export FEATURECAM_MODEL_ROOT=/path/to/models
#   export FEATURECAM_JUDGE=/path/to/Llama-Guard-3-8B
#   source scripts/env.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export FEATURECAM_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export FEATURECAM_SRC="$FEATURECAM_ROOT/src"
export FEATURECAM_DATA="$FEATURECAM_ROOT/data"
export FEATURECAM_OUT="${FEATURECAM_OUT:-$FEATURECAM_DATA/diagnostics}"

# Models directory (required for full runs)
export FEATURECAM_MODEL_ROOT="${FEATURECAM_MODEL_ROOT:-$FEATURECAM_ROOT/models}"
export FEATURECAM_JUDGE="${FEATURECAM_JUDGE:-$FEATURECAM_MODEL_ROOT/Llama-Guard-3-8B}"
export FEATURECAM_SAFETY_DIR="${FEATURECAM_SAFETY_DIR:-$FEATURECAM_DATA/safety_weights}"

# Localization prompt sets for adaptive relocalization (not bundled in the slim
# release; see data/raw_datasets/README.md).
export FEATURECAM_LOCALIZATION_DIR="${FEATURECAM_LOCALIZATION_DIR:-$FEATURECAM_DATA/raw_datasets}"

# Prefer the active python; override with FEATURECAM_PYTHON if needed.
export FEATURECAM_PYTHON="${FEATURECAM_PYTHON:-python}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$FEATURECAM_OUT"
cd "$FEATURECAM_SRC"

echo "[featurecam] ROOT=$FEATURECAM_ROOT"
echo "[featurecam] MODEL_ROOT=$FEATURECAM_MODEL_ROOT"
echo "[featurecam] JUDGE=$FEATURECAM_JUDGE"
echo "[featurecam] SAFETY_DIR=$FEATURECAM_SAFETY_DIR"
echo "[featurecam] LOCALIZATION_DIR=$FEATURECAM_LOCALIZATION_DIR"
echo "[featurecam] OUT=$FEATURECAM_OUT"
echo "[featurecam] PYTHON=$FEATURECAM_PYTHON"
