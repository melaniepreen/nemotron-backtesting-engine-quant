#!/usr/bin/env python3
"""Run round-end feedback loop (Claude summary + param re-tuning)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.feedback.round_end import run_round_end_feedback


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-end feedback and re-tuning")
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--trades-file", type=Path, help="JSON file with trade log")
    args = parser.parse_args()

    settings = Settings.load()
    trades: list[dict] = []
    if args.trades_file and args.trades_file.exists():
        with args.trades_file.open(encoding="utf-8") as f:
            trades = json.load(f)

    updated = run_round_end_feedback(trades, args.round, settings)
    print(f"Updated config/params.json for round {args.round}")
    print(json.dumps(updated.get("last_round_summary", {}), indent=2))


if __name__ == "__main__":
    main()
