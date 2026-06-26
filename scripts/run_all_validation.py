#!/usr/bin/env python3
"""Run all four validation shards + merge — single command (Northflank-equivalent).

Mirrors the four parallel Northflank jobs (EMA/VG × FX/crypto) then merges
shard JSON into config/params.json.

Usage (PowerShell):
    $env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_all_validation.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    from quanthack.ops.tasks import run_all_validation_shards

    code = run_all_validation_shards(on_line=print)
    sys.exit(code)


if __name__ == "__main__":
    main()
