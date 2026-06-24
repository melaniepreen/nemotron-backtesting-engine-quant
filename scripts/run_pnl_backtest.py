#!/usr/bin/env python3
"""Run the real P&L backtest, rank symbols by out-of-sample edge, and write
the validated survivors into config/params.json under the 'validated' key.

Data source priority:
  1. MetaTrader 5 (live historical bars + real spread for cost estimate)
  2. Disk parquet via load_symbol_bars (if data/training is populated)

Usage (PowerShell):
    $env:PYTHONUTF8=1; python scripts/run_pnl_backtest.py
    $env:PYTHONUTF8=1; python scripts/run_pnl_backtest.py --forex-only --bars 8000
    $env:PYTHONUTF8=1; python scripts/run_pnl_backtest.py --no-write   # report only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.backtest.pnl_backtest import backtest_symbol, is_validated
from quanthack.config import Settings
from quanthack.data.features import add_features
from quanthack.execution.mt5_client import MT5Client
from quanthack.risk.stops import pip_size

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("pnl_backtest")

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # type: ignore[assignment]


def parse_method(best_method: str) -> dict:
    """Turn a method tag like 'sma_k15' / 'ema_l0.20' / 'momentum_w30' into config."""
    if best_method.startswith("momentum_w"):
        return {"expert": "volatile", "method": "momentum", "window": int(best_method.split("_w")[1])}
    if best_method.startswith("sma_k"):
        return {"expert": "stable", "method": "sma", "k": int(best_method.split("_k")[1])}
    if best_method.startswith("wma_k"):
        return {"expert": "stable", "method": "wma", "k": int(best_method.split("_k")[1])}
    if best_method.startswith("ema_l"):
        return {"expert": "stable", "method": "ema", "lambda": float(best_method.split("_l")[1])}
    return {"expert": "stable", "method": "sma", "k": 20}


def bars_from_mt5(client: MT5Client, settings: Settings, symbol: str, count: int) -> pd.DataFrame | None:
    try:
        raw = client.fetch_bars(symbol, count=count)
    except Exception as exc:
        logger.warning("MT5 fetch_bars failed for %s: %s", symbol, exc)
        return None
    df = pd.DataFrame(raw)
    if df.empty:
        return None
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
    cfg = settings.defaults
    df = add_features(
        df,
        vol_window=cfg.get("vol_window", 20),
        atr_period=cfg.get("atr_period", 14),
        ema_short=cfg.get("ema_short", 12),
        ema_long=cfg.get("ema_long", 26),
    )
    return df


def bars_from_disk(settings: Settings, symbol: str) -> pd.DataFrame | None:
    try:
        from quanthack.data.loader import load_symbol_bars

        return load_symbol_bars(settings.data_dir, symbol, defaults=settings.defaults)
    except Exception:
        return None


def estimate_cost_price(client: MT5Client, symbol: str, commission_pips: float, cost_mult: float) -> float:
    """Round-trip cost in price units: spread (from MT5) * mult + commission buffer."""
    spread_price = 0.0
    if mt5 is not None:
        try:
            info = mt5.symbol_info(client.normalize_symbol(symbol))
            if info is not None and info.point:
                spread_price = float(info.spread) * float(info.point)
        except Exception:
            spread_price = 0.0
    if spread_price <= 0.0:
        # Fallback: assume 1.5 pips if MT5 didn't report a spread.
        spread_price = 1.5 * pip_size(symbol)
    commission = commission_pips * pip_size(symbol)
    return spread_price * cost_mult + commission


def main() -> None:
    parser = argparse.ArgumentParser(description="Real P&L backtest + edge selection")
    parser.add_argument("--symbol", type=str, default=None, help="Backtest one symbol only")
    parser.add_argument("--forex-only", action="store_true", help="FX pairs only")
    parser.add_argument("--bars", type=int, default=6000, help="Historical M15 bars to pull from MT5")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Train/test split ratio")
    parser.add_argument("--max-hold", type=int, default=16, help="Max bars to hold a position")
    parser.add_argument("--commission-pips", type=float, default=0.5, help="Commission buffer per round-trip (pips)")
    parser.add_argument("--cost-mult", type=float, default=1.0, help="Multiplier on the measured spread")
    parser.add_argument("--min-sharpe", type=float, default=0.0, help="Min OOS Sharpe to validate")
    parser.add_argument("--min-pf", type=float, default=1.0, help="Min OOS profit factor to validate")
    parser.add_argument("--no-write", action="store_true", help="Report only; do not modify params.json")
    parser.add_argument("--output", type=Path, default=None, help="Report JSON output path")
    args = parser.parse_args()

    settings = Settings.load()

    if args.symbol:
        symbols = [args.symbol]
    elif args.forex_only:
        symbols = settings.fx_pairs
    else:
        symbols = settings.fx_pairs + settings.metals + settings.crypto

    client = MT5Client(settings)
    mt5_ok = False
    try:
        client.initialize()
        mt5_ok = True
        logger.info("MT5 connected — sourcing %d bars per symbol", args.bars)
    except Exception as exc:
        logger.warning("MT5 unavailable (%s) — will try disk parquet", exc)

    report: dict = {"generated": datetime.now().isoformat(), "symbols": {}}
    validated: dict = {}

    for symbol in symbols:
        bars = None
        if mt5_ok:
            bars = bars_from_mt5(client, settings, symbol, args.bars)
        if bars is None:
            bars = bars_from_disk(settings, symbol)
        if bars is None or len(bars) < 120:
            logger.warning("%s: no usable data, skipping", symbol)
            report["symbols"][symbol] = {"error": "no_data"}
            continue

        cost_price = estimate_cost_price(client, symbol, args.commission_pips, args.cost_mult) if mt5_ok else 1.5 * pip_size(symbol)
        result = backtest_symbol(bars, symbol, settings, cost_price, args.train_ratio, args.max_hold)
        report["symbols"][symbol] = result

        if "oos" not in result:
            logger.info("%s: %s", symbol, result.get("error", "no result"))
            continue

        oos = result["oos"]
        valid = is_validated(oos, args.min_sharpe, args.min_pf)
        flag = "VALIDATED" if valid else "rejected"
        logger.info(
            "%-8s best=%-12s OOS sharpe=%6.2f pf=%5.2f win=%4.0f%% trades=%3d  -> %s",
            symbol, result["best_method"], oos["sharpe"], oos["profit_factor"],
            oos["win_rate"] * 100, oos["num_trades"], flag,
        )

        if valid:
            cfg = parse_method(result["best_method"])
            payoff = abs(oos["avg_win"] / oos["avg_loss"]) if oos["avg_loss"] else settings.rr_ratio
            validated[symbol] = {
                **cfg,
                "win_prob": oos["win_rate"],
                "payoff_ratio": round(payoff, 4),
                "sharpe": oos["sharpe"],
                "profit_factor": oos["profit_factor"],
                "num_trades": oos["num_trades"],
            }

    if mt5_ok:
        client.shutdown()

    # Write the full report.
    report["validated"] = validated
    out_dir = settings.root_dir / "data" / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output or (out_dir / f"pnl_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 64)
    print("  VALIDATED EDGE (OOS, after costs)")
    print("=" * 64)
    if validated:
        for sym, v in sorted(validated.items(), key=lambda kv: kv[1]["sharpe"], reverse=True):
            print(f"  {sym:8s} {v['method']:9s} win={v['win_prob']*100:4.0f}%  payoff={v['payoff_ratio']:.2f}  sharpe={v['sharpe']:.2f}")
    else:
        print("  NONE — no symbol showed positive out-of-sample edge after costs.")
        print("  This is the honest result: the current signal has no demonstrable edge.")
    print(f"\n  Full report: {report_path}")

    # Merge validated survivors into params.json.
    if not args.no_write:
        params_path = settings.root_dir / "config" / "params.json"
        params: dict = {}
        if params_path.exists():
            with params_path.open(encoding="utf-8") as f:
                params = json.load(f)
        params["validated"] = validated
        with params_path.open("w", encoding="utf-8") as f:
            json.dump(params, f, indent=2)
        print(f"  Wrote {len(validated)} validated combo(s) to {params_path}")
    else:
        print("  (--no-write: params.json not modified)")


if __name__ == "__main__":
    main()
