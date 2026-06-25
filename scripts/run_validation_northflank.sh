#!/usr/bin/env bash
# Northflank validation job — history cache only (no MT5 on Linux).
# Mount repo at /app with data/history/*.parquet present.
set -euo pipefail

cd "$(dirname "$0")/.."

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

python scripts/run_validation.py \
  --fast \
  --days 0 \
  --train 2000 \
  --step 250 \
  "$@"
