#!/usr/bin/env python3
"""Verify MT5 connection, account info, and symbol availability."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.execution.mt5_client import MT5Client


def main() -> None:
    settings = Settings.load()
    client = MT5Client(settings)

    try:
        client.initialize()
    except Exception as exc:
        print(f"FAILED to initialize MT5: {exc}")
        print("Ensure MT5 terminal is open and logged in.")
        sys.exit(1)

    try:
        summary = client.account_summary()
        print("MT5 connection OK")
        print(f"  Login:   {summary['login']}")
        print(f"  Server:  {summary['server']}")
        print(f"  Equity:  {summary['equity']:.2f}")
        print(f"  Balance: {summary['balance']:.2f}")
        print(f"  Leverage: 1:{summary['leverage']}")

        print("\nSymbol mapping:")
        for sym in settings.fx_pairs[:3]:
            try:
                details = client.symbol_details(sym)
                mapped = client.normalize_symbol(sym)
                print(
                    f"  {sym} -> {mapped} | stops_level={details['trade_stops_level']} "
                    f"min_vol={details['volume_min']}"
                )
            except Exception as exc:
                print(f"  {sym}: NOT AVAILABLE ({exc})")

        print("\nReady. Next steps:")
        print("  python scripts/run_live.py --once --demo")
        print("  Set LIVE_TRADING=true in .env for real orders")
    finally:
        client.shutdown()


if __name__ == "__main__":
    main()
