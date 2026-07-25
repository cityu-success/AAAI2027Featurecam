#!/usr/bin/env bash
# CPU/GPU smoke: FeatureCam core identity tests (no model weights required).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$SCRIPT_DIR/env.sh"
"$FEATURECAM_PYTHON" -u featurecam_core.py
echo "[smoke] featurecam_core identity tests passed"
