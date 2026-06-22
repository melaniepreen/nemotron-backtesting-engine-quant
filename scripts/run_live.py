#!/usr/bin/env python3
"""Live trading runner — 15-minute cycle or single-shot test."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.feedback.round_end import run_round_end_feedback
from quanthack.pipeline import TradingPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def save_trade_log(pipeline: TradingPipeline, settings: Settings) -> Path | None:
    """Save pipeline.trade_log to a timestamped JSON file and return the path."""
    if not pipeline.trade_log:
        logging.info("No trades to save.")
        return None
    log_dir = settings.root_dir / "data" / "trade_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = log_dir / f"trades_round{settings.competition_round}_{ts}.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(pipeline.trade_log, f, indent=2, default=str)
    logging.info("Trade log saved: %s (%d trades)", path, len(pipeline.trade_log))
    return path


def run_round_end(trade_log_path: Path | None, settings: Settings) -> None:
    """Run Anthropic round-end feedback and update params.json."""
    trades: list[dict] = []
    if trade_log_path and trade_log_path.exists():
        with trade_log_path.open(encoding="utf-8") as f:
            trades = json.load(f)
    if not trades:
        logging.warning("Round-end skipped — no trades in log.")
        return
    logging.info("Running round-end feedback for round %d...", settings.competition_round)
    updated = run_round_end_feedback(trades, settings.competition_round, settings)
    summary = updated.get("last_round_summary", {})
    print("\n=== Round-end summary ===")
    print(json.dumps(summary, indent=2))
    print("=========================\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Quanthack live trading pipeline")
    parser.add_argument("--once", action="store_true", help="Run a single cycle then exit")
    parser.add_argument("--demo", action="store_true", help="Dry-run (no real orders)")
    parser.add_argument("--symbol", type=str, default=None, help="Trade one symbol only")
    parser.add_argument("--nemotron", action="store_true", help="Use Nemotron regime classifier")
    parser.add_argument("--interval", type=int, default=15, help="Loop interval in minutes")
    parser.add_argument("--no-round-end", action="store_true", help="Skip round-end report on exit")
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

    if args.symbol:
        symbols = [args.symbol]
    else:
        symbols = settings.fx_pairs + settings.metals + settings.crypto

    def run_once() -> None:
        results = pipeline.run_cycle(symbols=symbols, dry_run=args.demo or not settings.live_trading)
        for sym, res in zip(symbols, results):
            if res is None:
                print(f"{sym}: no signal")
            elif res.success:
                print(f"{sym}: OK retcode={res.retcode} ({res.comment})")
            else:
                print(f"{sym}: FAILED retcode={res.retcode} ({res.comment})")

    trade_log_path: Path | None = None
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
        trade_log_path = save_trade_log(pipeline, settings)
        pipeline.disconnect()

    if not args.no_round_end and not args.once:
        run_round_end(trade_log_path, settings)


if __name__ == "__main__":
    main()
