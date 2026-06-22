#!/usr/bin/env python3
"""Live trading runner — 15-minute cycle or single-shot test."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.pipeline import TradingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Quanthack live trading pipeline")
    parser.add_argument("--once", action="store_true", help="Run a single cycle then exit")
    parser.add_argument("--demo", action="store_true", help="Dry-run (no real orders)")
    parser.add_argument("--symbol", type=str, default=None, help="Trade one symbol only")
    parser.add_argument("--nemotron", action="store_true", help="Use Nemotron regime classifier")
    parser.add_argument("--interval", type=int, default=15, help="Loop interval in minutes")
    args = parser.parse_args()

    settings = Settings.load()
    if args.demo:
        settings.live_trading = False

    pipeline = TradingPipeline(settings, use_nemotron=args.nemotron)

    try:
        pipeline.connect()
    except Exception as exc:
        logging.error("MT5 connect failed: %s", exc)
        sys.exit(1)

    symbols = [args.symbol] if args.symbol else settings.fx_pairs

    def run_once() -> None:
        results = pipeline.run_cycle(symbols=symbols, dry_run=args.demo or not settings.live_trading)
        for sym, res in zip(symbols, results):
            if res is None:
                print(f"{sym}: no signal")
            elif res.success:
                print(f"{sym}: OK retcode={res.retcode} ({res.comment})")
            else:
                print(f"{sym}: FAILED retcode={res.retcode} ({res.comment})")

    try:
        if args.once:
            run_once()
        else:
            interval_sec = args.interval * 60
            logging.info("Starting loop every %d minutes on %s", args.interval, symbols)
            while True:
                run_once()
                logging.info("Sleeping %d seconds until next cycle...", interval_sec)
                time.sleep(interval_sec)
    except KeyboardInterrupt:
        logging.info("Stopped by user")
    finally:
        pipeline.disconnect()


if __name__ == "__main__":
    main()
