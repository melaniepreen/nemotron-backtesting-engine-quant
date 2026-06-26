#!/usr/bin/env bash
# Run after all four shard jobs finish. Merges shards -> config/params.json validated block.
source "$(dirname "$0")/_common.sh"

"$PYTHON" scripts/merge_validation_shards.py \
  --shard-dir "$SHARD_DIR" \
  "$@"
