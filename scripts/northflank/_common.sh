#!/usr/bin/env bash
# Shared env for Northflank validation shards (Linux, no MT5).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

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
    echo "  Or set runtime command to: /cnb/lifecycle/launcher bash scripts/northflank/..." >&2
    exit 127
  fi
}
