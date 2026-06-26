#!/usr/bin/env bash
# Shared env for Northflank validation shards (Linux, no MT5).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

mkdir -p "$ROOT/data"

# CNB runs from /workspace; Northflank volumes often mount at /app/data/...
_wire_volume() {
  local sub="$1"   # history | backtests
  local repo_path="$ROOT/data/$sub"
  local count=0

  if compgen -G "${repo_path}/*" > /dev/null 2>&1; then
    return 0
  fi

  for mount in "/app/data/$sub" "/workspace/data/$sub"; do
    if [ -d "$mount" ] && compgen -G "${mount}/*" > /dev/null 2>&1; then
      ln -sfn "$mount" "$repo_path"
      echo "==> Linked $repo_path -> $mount"
      count=1
      break
    fi
  done

  if [ "$sub" = "history" ] && compgen -G "${repo_path}/*_m15.parquet" > /dev/null 2>&1; then
    export QUANTHACK_HISTORY_DIR="$repo_path"
    echo "==> History: $(ls "${repo_path}"/*_m15.parquet 2>/dev/null | wc -l | tr -d ' ') parquet file(s) in $repo_path"
  elif [ "$sub" = "history" ] && [ "$count" -eq 0 ]; then
    echo "WARNING: No *_m15.parquet found. Mount volume at /app/data/history, run upload-help job, upload parquet." >&2
  fi
}

_wire_volume history
_wire_volume backtests

SHARD_DIR="${VALIDATION_SHARD_DIR:-data/backtests/shards}"
mkdir -p "$SHARD_DIR"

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
