#!/usr/bin/env python3
"""Run Stage 2 backtest grid search and write config/params.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.backtest.stage2_grid import run_backtest
from quanthack.config import Settings


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 2 backtest")
    parser.add_argument("--output", type=Path, default=None, help="Output params.json path")
    args = parser.parse_args()

    settings = Settings.load()
    if not settings.data_dir.exists():
        print(f"ERROR: Data dir missing: {settings.data_dir}")
        print("Run: python scripts/extract_data.py --build-cache")
        sys.exit(1)

    output_path = args.output or settings.root_dir / "config" / "params.json"
    result = run_backtest(settings, output_path)
    print(f"Wrote {output_path}")
    for sym, cfg in result.get("stable_expert", {}).items():
        print(f"  {sym}: k={cfg.get('k')} lambda={cfg.get('lambda')} rec={cfg.get('recommendation')}")


if __name__ == "__main__":
    main()
