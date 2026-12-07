#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
TIER="${1:-small}"
SEED="${2:-2026}"
OUT="${3:-results/run_${TIER}_${SEED}.json}"
python -m chronos run --tier "$TIER" --seed "$SEED" --output "$OUT"
