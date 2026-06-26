#!/usr/bin/env python3
"""Generate the one-day Pydantic AI daily report PDF on Desktop.

Runs a typed Agent (Nemotron via Doubleword/Gateway by default) inside a Logfire
span over ALL historical trade logs. Normally triggered at Ctrl+C via run_live.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.feedback.daily_report import write_daily_report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="One-day Pydantic AI daily report (historical trades + trader reflections) → Desktop PDF",
    )
    parser.add_argument(
        "--trades-file",
        type=Path,
        help="Trade log JSON (default: latest in data/trade_logs/)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Override Desktop (default: ~/Desktop or OneDrive/Desktop)",
    )
    args = parser.parse_args()

    settings = Settings.load()
    trade_log = args.trades_file
    if trade_log is None:
        log_dir = settings.root_dir / "data" / "trade_logs"
        if log_dir.is_dir():
            candidates = sorted(log_dir.glob("trades_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            trade_log = candidates[0] if candidates else None

    json_path, pdf_path = write_daily_report(
        settings,
        trade_log_path=trade_log,
        output_dir=args.output_dir,
    )
    print(f"JSON: {json_path}")
    print(f"Report: {pdf_path}")


if __name__ == "__main__":
    main()
