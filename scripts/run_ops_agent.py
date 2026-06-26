#!/usr/bin/env python3
"""Launch the Nemotron 3 Ultra popup ops console.

Opens a Tkinter window every time you run this script. Chat with Nemotron or
use Y/N workflow prompts to run validation, live trading, close positions,
and daily reports through the terminal.

Usage (PowerShell):
    pip install pydantic-ai fpdf2
    # .env: LOGFIRE_TOKEN, DOUBLEWORD_API_KEY (or NEMOTRON_API_KEY), REPORT_MODEL
    $env:DAILY_REPORT_TRADER_NAME="Morgan Chen"
    $env:PYTHONUTF8=1; .\.venv\Scripts\python.exe scripts/run_ops_agent.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    from quanthack.ops.ui import launch_console

    launch_console()


if __name__ == "__main__":
    main()
