#!/usr/bin/env bash
# Northflank validation job — history cache only (no MT5 on Linux).
# Mount repo at /app with data/history/*.parquet present.
# EMA: trailing 3yr history; visibility-geometric: trailing 5yr (when --method both).
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

source "$(dirname "$0")/northflank/_common.sh"

run_py scripts/run_validation.py \
  --fast \
  --days 0 \
  --train-years 1 \
  --step-years 0.25 \
  --ema-history-years 3 \
  --vg-history-years 5 \
  "$@"
