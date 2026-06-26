#!/usr/bin/env bash
# Northflank validation job — history cache only (no MT5 on Linux).
# Mount repo at /app with data/history/*.parquet present.
# EMA: trailing 3yr history; visibility-geometric: trailing 5yr (when --method both).
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

if command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
else
  PYTHON=python
fi

"$PYTHON" scripts/run_validation.py \
  --fast \
  --days 0 \
  --train-years 1 \
  --step-years 0.25 \
  --ema-history-years 3 \
  --vg-history-years 5 \
  "$@"
