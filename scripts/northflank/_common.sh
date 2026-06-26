#!/usr/bin/env bash
# Shared env for Northflank validation shards (Linux, no MT5).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONUTF8=1
export PYTHONPATH="${PYTHONPATH:-}:src"

SHARD_DIR="${VALIDATION_SHARD_DIR:-data/backtests/shards}"
mkdir -p "$SHARD_DIR"
