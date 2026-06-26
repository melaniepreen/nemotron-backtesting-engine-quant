#!/usr/bin/env bash
# Shard (d): VG-Regime validation — crypto only. Writes JSON shard; does not touch params.json.
source "$(dirname "$0")/_common.sh"

OUT="${SHARD_DIR}/shard_vg_crypto.json"
JOBS="${VALIDATION_JOBS:-$(nproc 2>/dev/null || echo 4)}"
echo "==> VG-Regime / crypto -> ${OUT} (jobs=${JOBS})"

"$PYTHON" scripts/run_validation.py \
  --days 0 \
  --no-mt5 \
  --method visibility_geometric \
  --crypto-only \
  --train-years 1 \
  --step-years 0.25 \
  --vg-history-years 5 \
  --insample-perm 50 \
  --wf-perm 30 \
  --jobs "$JOBS" \
  --no-pre-live-report \
  --no-write \
  --output "$OUT" \
  "$@"
