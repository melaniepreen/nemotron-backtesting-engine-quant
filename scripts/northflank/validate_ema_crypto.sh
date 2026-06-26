#!/usr/bin/env bash
# Shard (b): EMA validation — crypto only. Writes JSON shard; does not touch params.json.
source "$(dirname "$0")/_common.sh"

OUT="${SHARD_DIR}/shard_ema_crypto.json"
echo "==> EMA / crypto -> ${OUT}"

"$PYTHON" scripts/run_validation.py \
  --fast \
  --days 0 \
  --method ema \
  --crypto-only \
  --train-years 1 \
  --step-years 0.25 \
  --ema-history-years 3 \
  --no-write \
  --output "$OUT" \
  "$@"
