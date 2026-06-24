#!/usr/bin/env python3
"""Import crypto M15 OHLCV history via ccxt and cache it as parquet.

ccxt (https://github.com/ccxt/ccxt) gives a unified API over 100+ exchanges.
We page back through `fetch_ohlcv(symbol, '15m', since, limit)` to pull several
years of 15-minute candles, then write one parquet per symbol to data/history/,
where the validator picks them up.

Usage:
    python scripts/import_crypto_ccxt.py                      # all crypto, ~4y, binance
    python scripts/import_crypto_ccxt.py --years 5 --exchange binance
    python scripts/import_crypto_ccxt.py --symbol BTCUSD

Notes:
  - No API key needed for public OHLCV.
  - Our symbols map to the exchange's USDT spot pairs (BTCUSD -> BTC/USDT), which
    are the most liquid and deepest-history markets. USDT≈USD for backtesting.
  - Some competition tickers (e.g. BARUSD) may not exist on the exchange; those
    are skipped with a warning rather than failing the whole run.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.config import Settings
from quanthack.data.loader import write_m15_history

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("import_ccxt")

HISTORY_DIR = ROOT / "data" / "history"

# Map our competition tickers to exchange spot markets (USDT ≈ USD).
SYMBOL_MAP = {
    "BTCUSD": "BTC/USDT",
    "ETHUSD": "ETH/USDT",
    "SOLUSD": "SOL/USDT",
    "XRPUSD": "XRP/USDT",
    "BARUSD": "BAR/USDT",   # FC Barcelona fan token; may be missing/illiquid
    "BNBUSD": "BNB/USDT",
}


def fetch_all_ohlcv(exchange, market: str, since_ms: int, timeframe: str = "15m") -> list[list]:
    """Page forward from `since_ms` to now, respecting the exchange rate limit."""
    all_rows: list[list] = []
    limit = 1000
    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    cursor = since_ms
    now = exchange.milliseconds()
    while cursor < now:
        batch = exchange.fetch_ohlcv(market, timeframe=timeframe, since=cursor, limit=limit)
        if not batch:
            break
        all_rows.extend(batch)
        last_ts = batch[-1][0]
        # Advance past the last candle; stop if the exchange stops advancing.
        cursor = last_ts + tf_ms
        if len(batch) < limit and cursor < now:
            # Reached the end of available history for this market.
            break
        time.sleep((exchange.rateLimit or 200) / 1000.0)
        logger.info("  %s: %d bars so far (through %s)", market, len(all_rows),
                    pd.to_datetime(last_ts, unit="ms"))
    return all_rows


def ohlcv_to_df(rows: list[list]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ms", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["ms"]).sort_values("ms")
    df["time"] = pd.to_datetime(df["ms"], unit="ms", utc=True)
    return df[["time", "open", "high", "low", "close", "volume"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Import crypto M15 history via ccxt")
    parser.add_argument("--exchange", type=str, default="binance", help="ccxt exchange id")
    parser.add_argument("--years", type=float, default=4.0, help="How many years back to fetch")
    parser.add_argument("--symbol", type=str, default=None, help="Import one symbol only")
    args = parser.parse_args()

    try:
        import ccxt
    except ImportError:
        raise SystemExit("ccxt not installed. Run: pip install ccxt")

    settings = Settings.load()
    symbols = [args.symbol] if args.symbol else list(settings.crypto)
    logger.info("Target crypto symbols: %s", symbols)

    if not hasattr(ccxt, args.exchange):
        raise SystemExit(f"Unknown ccxt exchange: {args.exchange}")
    exchange = getattr(ccxt, args.exchange)({"enableRateLimit": True})
    exchange.load_markets()

    since_ms = exchange.milliseconds() - int(args.years * 365 * 24 * 60 * 60 * 1000)

    written: dict[str, int] = {}
    for sym in symbols:
        market = SYMBOL_MAP.get(sym, sym.replace("USD", "/USDT"))
        if market not in exchange.markets:
            logger.warning("%s -> %s not listed on %s, skipping", sym, market, args.exchange)
            continue
        logger.info("Fetching %s (%s) ~%.1f years of 15m candles...", sym, market, args.years)
        try:
            rows = fetch_all_ohlcv(exchange, market, since_ms)
        except Exception as exc:
            logger.warning("Failed to fetch %s: %s", market, exc)
            continue
        if not rows:
            logger.warning("%s: no data returned", market)
            continue
        df = ohlcv_to_df(rows)
        path = write_m15_history(HISTORY_DIR, sym, df)
        written[sym] = len(df)
        logger.info("%s: %d M15 bars -> %s", sym, len(df), path)

    print("\n" + "=" * 60)
    print("  CCXT CRYPTO IMPORT SUMMARY")
    print("=" * 60)
    if written:
        for sym, n in sorted(written.items()):
            print(f"  {sym:8s} {n:>8,d} M15 bars  (~{n / (96 * 365):.1f} yr)")
    else:
        print("  Nothing imported.")
    print(f"\n  Written to: {HISTORY_DIR}")
    print("  Next: python scripts/run_validation.py --symbol BTCUSD --days 0")


if __name__ == "__main__":
    main()
