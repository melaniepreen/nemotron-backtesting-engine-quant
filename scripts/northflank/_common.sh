#!/usr/bin/env bash
# Shared env for Northflank validation shards (Linux, no MT5).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

# Heroku/CNB buildpack images expose python3, not always `python`.
if command -v python3 >/dev/null 2>&1; then
  PYTHON=python3
elif command -v python >/dev/null 2>&1; then
  PYTHON=python
else
  echo "ERROR: python3/python not found on PATH" >&2
  exit 127
fi

SHARD_DIR="${VALIDATION_SHARD_DIR:-data/backtests/shards}"
mkdir -p "$SHARD_DIR"
