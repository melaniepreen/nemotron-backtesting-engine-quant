#!/usr/bin/env bash
# Shard (a): EMA validation — FX pairs only. Writes JSON shard; does not touch params.json.
source "$(dirname "$0")/_common.sh"

OUT="${SHARD_DIR}/shard_ema_forex.json"
echo "==> EMA / forex -> ${OUT}"

"$PYTHON" scripts/run_validation.py \
  --fast \
  --days 0 \
  --method ema \
  --forex-only \
  --train-years 1 \
  --step-years 0.25 \
  --ema-history-years 3 \
  --no-write \
  --output "$OUT" \
  "$@"
