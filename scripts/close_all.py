#!/usr/bin/env python3
"""Close open positions at market.

By default closes only this bot's positions (filtered by magic_number).
Always preview first with --demo before closing for real.

Examples:
  python scripts/close_all.py --demo            # preview this bot's positions
  python scripts/close_all.py                   # close this bot's positions
  python scripts/close_all.py --all --demo      # preview ALL positions
  python scripts/close_all.py --symbol EURUSD   # close one symbol only
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.execution.mt5_client import MT5Client

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Close open MT5 positions")
    parser.add_argument("--demo", action="store_true", help="Dry-run: list what would be closed, send nothing")
    parser.add_argument("--all", action="store_true", help="Close ALL positions, not just this bot's (magic)")
    parser.add_argument("--symbol", type=str, default=None, help="Close one symbol only")
    args = parser.parse_args()

    settings = Settings.load()
    client = MT5Client(settings)

    try:
        client.initialize()
    except Exception as exc:
        logging.error("MT5 connect failed: %s", exc)
        sys.exit(1)

    magic_only = not args.all
    try:
        positions = client.open_positions(args.symbol, magic_only=magic_only)
        scope = "this bot's" if magic_only else "ALL"
        if not positions:
            print(f"No {scope} open positions to close.")
            return

        print(f"Found {len(positions)} {scope} open position(s):")
        for p in positions:
            print(f"  {p['symbol']:<10} {p['type']:<4} vol={p['volume']:<8} ticket={p['ticket']}")

        results = client.close_all(symbol=args.symbol, magic_only=magic_only, dry_run=args.demo)

        verb = "Would close" if args.demo else "Closed"
        ok = sum(1 for r in results if r.success)
        print(f"\n{verb} {ok}/{len(results)} position(s):")
        for r in results:
            status = "OK" if r.success else "FAILED"
            print(f"  {r.symbol:<10} {status} retcode={r.retcode} ({r.comment})")
        if args.demo:
            print("\nThis was a dry-run. Re-run without --demo to close for real.")
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
