#!/usr/bin/env bash
# Shard (c): VG-Regime validation — FX pairs only. Writes JSON shard; does not touch params.json.
source "$(dirname "$0")/_common.sh"

OUT="${SHARD_DIR}/shard_vg_forex.json"
JOBS="${VALIDATION_JOBS:-$(nproc 2>/dev/null || echo 4)}"
echo "==> VG-Regime / forex -> ${OUT} (jobs=${JOBS})"

"$PYTHON" scripts/run_validation.py \
  --days 0 \
  --no-mt5 \
  --method visibility_geometric \
  --forex-only \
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
