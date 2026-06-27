#!/usr/bin/env bash
# Shared env for Northflank validation shards (Linux, no MT5).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

mkdir -p "$ROOT/data"

# Northflank mounts quanthack-data at /app/data/history (not /app/data).
# Shard JSON must live on that same volume or merge cannot see them.
HISTORY_VOL=""
for mount in "/app/data/history" "/workspace/data/history"; do
  if [ -d "$mount" ]; then
    HISTORY_VOL="$mount"
    break
  fi
done

_wire_history() {
  local repo_path="$ROOT/data/history"
  if [ -n "$HISTORY_VOL" ]; then
    ln -sfn "$HISTORY_VOL" "$repo_path"
    echo "==> Linked $repo_path -> $HISTORY_VOL"
    export QUANTHACK_HISTORY_DIR="$repo_path"
    local n
    n="$(ls "${repo_path}"/*_m15.parquet 2>/dev/null | wc -l | tr -d ' ')"
    echo "==> History: ${n} parquet file(s) in $repo_path"
    return 0
  fi
  if compgen -G "${repo_path}/*_m15.parquet" > /dev/null 2>&1; then
    export QUANTHACK_HISTORY_DIR="$repo_path"
    echo "==> History: $(ls "${repo_path}"/*_m15.parquet 2>/dev/null | wc -l | tr -d ' ') parquet file(s) in $repo_path"
    return 0
  fi
  echo "WARNING: No *_m15.parquet found. Mount volume at /app/data/history, run upload-help, upload parquet." >&2
}

_wire_history

if [ -n "${VALIDATION_SHARD_DIR:-}" ]; then
  SHARD_DIR="$VALIDATION_SHARD_DIR"
else
  if [ -n "$HISTORY_VOL" ]; then
    # Persistent shard output — sibling folder on the history volume.
    SHARD_DIR="${HISTORY_VOL}/shards"
  else
    SHARD_DIR="$ROOT/data/backtests/shards"
  fi
fi
mkdir -p "$SHARD_DIR"
echo "==> Shard dir: $SHARD_DIR"

# Keep repo-relative path for logs / local dev compatibility.
mkdir -p "$ROOT/data/backtests"
if [ "$SHARD_DIR" != "$ROOT/data/backtests/shards" ]; then
  ln -sfn "$SHARD_DIR" "$ROOT/data/backtests/shards"
fi

# validate-merge writes params.json to the persistent volume when mounted.
PARAMS_FILE="${VALIDATION_PARAMS_FILE:-$ROOT/config/params.json}"
for mount in "/app/config" "/workspace/config"; do
  if [ -d "$mount" ]; then
    PARAMS_FILE="$mount/params.json"
    mkdir -p "$mount"
    echo "==> params.json target: $PARAMS_FILE"
    break
  fi
done

# CNB/Heroku buildpack images often have no python on PATH unless the launcher runs.
run_py() {
  if [ -x /cnb/lifecycle/launcher ]; then
    /cnb/lifecycle/launcher python3 "$@"
  elif command -v python3 >/dev/null 2>&1; then
    python3 "$@"
  elif command -v python >/dev/null 2>&1; then
    python "$@"
  else
    echo "ERROR: python3 not found. Rebuild the job after pushing latest scripts." >&2
    exit 127
  fi
}
