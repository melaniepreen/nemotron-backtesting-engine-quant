#!/usr/bin/env python3
"""Live trading runner — 15-minute cycle or single-shot test."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

# Competition metrics reset at 10PM each day (start of each elimination round).
ROUND_RESET_HOUR = 22


def round_anchor(now: datetime) -> datetime:
    """Most recent 10PM boundary — identifies which round `now` belongs to."""
    anchor = now.replace(hour=ROUND_RESET_HOUR, minute=0, second=0, microsecond=0)
    if now < anchor:
        anchor -= timedelta(days=1)
    return anchor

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


def _enrich_with_pnl(pipeline: TradingPipeline, trades: list[dict], since_ts: float) -> None:
    """Merge realized per-symbol P&L from MT5 deal history into the trade log.

    NOTE: MT5 deal history gives per-symbol aggregate profit, not per-order
    outcome. We attribute the symbol's net sign to each of its trades, which is
    an approximation good enough to estimate per-(symbol, regime) edge.
    """
    try:
        pnl = pipeline.mt5.closed_pnl(since_ts)
    except Exception as exc:
        logging.warning("Could not fetch closed P&L: %s", exc)
        return
    for t in trades:
        sym = t.get("symbol")
        if sym in pnl:
            t["profit"] = pnl[sym]


def run_round_end(
    pipeline: TradingPipeline,
    trade_log_path: Path | None,
    settings: Settings,
    since_ts: float,
) -> None:
    """Run Anthropic round-end feedback and update params.json."""
    trades: list[dict] = []
    if trade_log_path and trade_log_path.exists():
        with trade_log_path.open(encoding="utf-8") as f:
            trades = json.load(f)
    if not trades:
        logging.warning("Round-end skipped — no trades in log.")
        return
    _enrich_with_pnl(pipeline, trades, since_ts)
    logging.info("Running round-end feedback for round %d...", settings.competition_round)
    updated = run_round_end_feedback(
        trades,
        settings.competition_round,
        settings,
        equity_returns_15m=list(pipeline.equity_returns_15m),
        phase="finals" if settings.defaults.get("profile") == "finals_24h" else "elimination",
    )
    summary = updated.get("last_round_summary", {})
    print("\n=== Round-end summary ===")
    print(json.dumps(summary, indent=2, default=str))
    print("=========================\n")
    daily = updated.get("last_daily_report", {})
    if daily:
        print(f"Daily PDF report date: {daily.get('report_date', 'n/a')} (see Desktop)\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Quanthack live trading pipeline")
    parser.add_argument("--once", action="store_true", help="Run a single cycle then exit")
    parser.add_argument("--demo", action="store_true", help="Dry-run (no real orders)")
    parser.add_argument("--symbol", type=str, default=None, help="Trade one symbol only")
    parser.add_argument("--interval", type=int, default=15, help="Loop interval in minutes")
    parser.add_argument("--no-round-end", action="store_true", help="Skip round-end report on exit")
    parser.add_argument("--forex-only", action="store_true", help="Trade FX pairs only (skip metals and crypto)")
    parser.add_argument("--crypto-only", action="store_true", help="Trade crypto only (skip FX and metals)")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass validated gate; trade with EMA (default lambda if symbol not in params.json)",
    )
    args = parser.parse_args()

    settings = Settings.load()
    if args.demo:
        settings.live_trading = False

    pipeline = TradingPipeline(settings)

    try:
        pipeline.connect()
    except Exception as exc:
        logging.error("MT5 connect failed: %s", exc)
        sys.exit(1)

    if args.symbol:
        symbols = [args.symbol]
    elif args.crypto_only:
        symbols = settings.crypto
        logging.info("Crypto-only mode: trading %s", symbols)
    elif args.forex_only:
        symbols = settings.fx_pairs
        logging.info("Forex-only mode: trading %s", symbols)
    else:
        symbols = settings.fx_pairs + settings.metals + settings.crypto

    def run_once() -> None:
        results = pipeline.run_cycle(
            symbols=symbols,
            dry_run=args.demo or not settings.live_trading,
            ignore_validation=args.force,
        )
        for sym, res in zip(symbols, results):
            if res is None:
                print(f"{sym}: no signal")
            elif res.success:
                print(f"{sym}: OK retcode={res.retcode} ({res.comment})")
            else:
                print(f"{sym}: FAILED retcode={res.retcode} ({res.comment})")

    trade_log_path: Path | None = None
    round_start_ts = time.time()
    try:
        if args.once:
            run_once()
        else:
            interval_sec = args.interval * 60
            logging.info("Starting loop every %d minutes on %s", args.interval, symbols)
            current_anchor = round_anchor(datetime.now())
            try:
                pipeline.start_new_round(pipeline.mt5.get_equity())
            except Exception:
                pipeline.start_new_round()
            while True:
                # 10PM rollover: close out the finished round, then reset risk state.
                new_anchor = round_anchor(datetime.now())
                if new_anchor != current_anchor:
                    logging.info("Round rollover at %s — running round-end + reset", new_anchor)
                    rolled_path = save_trade_log(pipeline, settings)
                    if not args.no_round_end:
                        run_round_end(pipeline, rolled_path, settings, round_start_ts)
                    pipeline.trade_log.clear()
                    try:
                        pipeline.start_new_round(pipeline.mt5.get_equity())
                    except Exception:
                        pipeline.start_new_round()
                    round_start_ts = time.time()
                    current_anchor = new_anchor

                run_once()
                logging.info("Sleeping %d seconds until next cycle...", interval_sec)
                time.sleep(interval_sec)
    except KeyboardInterrupt:
        logging.info("Stopped by user")
    finally:
        trade_log_path = save_trade_log(pipeline, settings)
        # Run the round-end report while MT5 is still connected (needs deal history).
        if not args.no_round_end and not args.once:
            run_round_end(pipeline, trade_log_path, settings, round_start_ts)
        pipeline.disconnect()


if __name__ == "__main__":
    main()
