#!/usr/bin/env python3
"""Robust strategy validation — the 4-stage Monte Carlo Permutation workflow.

For every in-scope symbol this runs, in order:

  1. In-sample optimisation        (grid-search the EMA parameter)
  2. In-sample MCPT                 (is the edge better than random? p-value)
  3. Walk-forward test              (true out-of-sample performance)
  4. Walk-forward MCPT              (final significance check on unseen data)

Only symbols that pass ALL four stages are written to config/params.json under
the 'validated' key, with their chosen EMA lambda. The live pipeline trades
nothing else.

Data source priority:
  1. MetaTrader 5 (live historical M15 bars + real spread for cost estimate)
  2. Disk parquet via load_symbol_bars (if data/training is populated)

Usage (PowerShell):
    $env:PYTHONUTF8=1; python scripts/run_validation.py
    $env:PYTHONUTF8=1; python scripts/run_validation.py --forex-only --bars 20000
    $env:PYTHONUTF8=1; python scripts/run_validation.py --no-write   # report only
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from quanthack.backtest.mcpt import validate_symbol
from quanthack.config import Settings
from quanthack.execution.mt5_client import MT5Client
from quanthack.risk.stops import pip_size

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("validation")

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # type: ignore[assignment]


def bars_from_mt5(client: MT5Client, symbol: str, count: int, days: int | None) -> pd.DataFrame | None:
    """Pull bars from MT5. If `days` is set, force a deep history download via
    copy_rates_range; otherwise use the last `count` cached bars.
    """
    try:
        if days:
            raw = client.fetch_bars_range(symbol, days_back=days)
        else:
            raw = client.fetch_bars(symbol, count=count)
    except Exception as exc:
        logger.warning("MT5 fetch failed for %s: %s", symbol, exc)
        return None
    df = pd.DataFrame(raw)
    if df.empty:
        return None
    return df


HISTORY_DIR = ROOT / "data" / "history"


def bars_from_history(settings: Settings, symbol: str) -> pd.DataFrame | None:
    """Deep M15 history imported by import_histdata.py / import_crypto_ccxt.py."""
    try:
        from quanthack.data.loader import load_m15_history

        return load_m15_history(HISTORY_DIR, symbol, defaults=settings.defaults)
    except Exception:
        return None


def bars_from_disk(settings: Settings, symbol: str) -> pd.DataFrame | None:
    """Legacy competition training parquet (tick data in data/training)."""
    try:
        from quanthack.data.loader import load_symbol_bars

        return load_symbol_bars(settings.data_dir, symbol, defaults=settings.defaults)
    except Exception:
        return None


def cost_in_log_units(client: MT5Client, symbol: str, commission_pips: float) -> float:
    """Round-trip cost expressed in log-return units (spread + commission)/price."""
    spread_price = 0.0
    ref_price = 1.0
    if mt5 is not None:
        try:
            info = mt5.symbol_info(client.normalize_symbol(symbol))
            if info is not None and info.point:
                spread_price = float(info.spread) * float(info.point)
                ref_price = float(info.ask) or float(info.bid) or 1.0
        except Exception:
            spread_price = 0.0
    if spread_price <= 0.0:
        spread_price = 1.5 * pip_size(symbol)
    commission = commission_pips * pip_size(symbol)
    total_price = spread_price + commission
    return total_price / ref_price if ref_price else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="4-stage MCPT strategy validation")
    parser.add_argument("--symbol", type=str, default=None, help="Validate one symbol only")
    parser.add_argument("--forex-only", action="store_true", help="FX pairs only")
    parser.add_argument("--crypto-only", action="store_true", help="Crypto only")
    parser.add_argument("--bars", type=int, default=20000, help="Cached M15 bars to pull (when --days is not used)")
    parser.add_argument("--days", type=int, default=365, help="Force-download this many days of M15 history (0 = use cached --bars instead)")
    parser.add_argument("--train", type=int, default=2000, help="Walk-forward training window (bars)")
    parser.add_argument("--step", type=int, default=250, help="Walk-forward step / OOS window (bars)")
    parser.add_argument("--insample-perm", type=int, default=200, help="In-sample permutations")
    parser.add_argument("--wf-perm", type=int, default=100, help="Walk-forward permutations")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance threshold for p-values")
    parser.add_argument("--commission-pips", type=float, default=0.5, help="Commission buffer per round-trip (pips)")
    parser.add_argument("--no-write", action="store_true", help="Report only; do not modify params.json")
    parser.add_argument("--output", type=Path, default=None, help="Report JSON output path")
    args = parser.parse_args()

    settings = Settings.load()

    if args.symbol:
        symbols = [args.symbol]
    elif args.forex_only:
        symbols = settings.fx_pairs
    elif args.crypto_only:
        symbols = settings.crypto
    else:
        symbols = settings.fx_pairs + settings.metals + settings.crypto

    days = args.days if args.days and args.days > 0 else None

    client = MT5Client(settings)
    mt5_ok = False
    try:
        client.initialize()
        mt5_ok = True
        if days:
            logger.info("MT5 connected — force-downloading %d days of M15 history per symbol", days)
        else:
            logger.info("MT5 connected — sourcing %d cached bars per symbol", args.bars)
    except Exception as exc:
        logger.warning("MT5 unavailable (%s) — will try disk parquet", exc)

    report: dict = {"generated": datetime.now().isoformat(), "config": vars(args), "symbols": {}}
    validated: dict = {}

    for symbol in symbols:
        # Priority: imported deep history > MT5 live feed > legacy training parquet.
        bars = bars_from_history(settings, symbol)
        source = "history-cache"
        if bars is None and mt5_ok:
            bars = bars_from_mt5(client, symbol, args.bars, days)
            source = "mt5"
        if bars is None:
            bars = bars_from_disk(settings, symbol)
            source = "training-parquet"
        if bars is not None:
            logger.info("%s: %d bars from %s", symbol, len(bars), source)
        if bars is None or len(bars) < args.train + 2 * args.step:
            n = 0 if bars is None else len(bars)
            logger.warning("%s: insufficient data (%d bars), skipping", symbol, n)
            report["symbols"][symbol] = {"error": "insufficient_data", "num_bars": n}
            continue

        close = bars["close"].to_numpy(dtype=float)
        cost = cost_in_log_units(client, symbol, args.commission_pips) if mt5_ok else 1.5 * pip_size(symbol)

        result = validate_symbol(
            close, symbol, cost=cost,
            train=args.train, step=args.step,
            insample_perm=args.insample_perm, wf_perm=args.wf_perm,
            alpha=args.alpha,
        )
        report["symbols"][symbol] = result.to_dict()

        flag = "PASS" if result.passed else "reject"
        logger.info(
            "%-8s lam=%.2f  IS pf=%5.2f p=%.3f | WF pf=%5.2f p=%.3f  -> %s",
            symbol, result.insample_lambda, result.insample_pf, result.insample_p,
            result.wf.get("profit_factor", 0.0), result.wf_p, flag,
        )

        if result.passed:
            validated[symbol] = {
                "expert": "stable",
                "method": "ema",
                "lambda": result.insample_lambda,
                "insample_pf": round(result.insample_pf, 4),
                "insample_p": round(result.insample_p, 4),
                "wf_pf": result.wf.get("profit_factor", 0.0),
                "wf_p": round(result.wf_p, 4),
            }

    if mt5_ok:
        client.shutdown()

    report["validated"] = validated
    out_dir = settings.root_dir / "data" / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output or (out_dir / f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("  VALIDATED EDGE — survived all 4 stages (in-sample + walk-forward MCPT)")
    print("=" * 70)
    if validated:
        for sym, v in validated.items():
            print(
                f"  {sym:8s} EMA lam={v['lambda']:.2f}  "
                f"IS pf={v['insample_pf']:.2f} (p={v['insample_p']:.3f})  "
                f"WF pf={v['wf_pf']:.2f} (p={v['wf_p']:.3f})"
            )
    else:
        print("  NONE — no symbol's edge was statistically significant after costs.")
        print("  This is the honest result: do not trade noise. Widen data or stand aside.")
    print(f"\n  Full report: {report_path}")

    if not args.no_write:
        params_path = settings.root_dir / "config" / "params.json"
        params: dict = {}
        if params_path.exists():
            with params_path.open(encoding="utf-8") as f:
                params = json.load(f)
        # Merge: keep previously-validated symbols not touched this run (e.g. a
        # forex-only run shouldn't wipe validated crypto), but drop any symbol we
        # re-tested this run that no longer passes.
        existing = params.get("validated", {}) or {}
        for sym in symbols:
            existing.pop(sym, None)
        existing.update(validated)
        params["validated"] = existing
        with params_path.open("w", encoding="utf-8") as f:
            json.dump(params, f, indent=2)
        print(f"  Wrote {len(validated)} validated symbol(s) this run; "
              f"{len(existing)} total in {params_path}")
    else:
        print("  (--no-write: params.json not modified)")


if __name__ == "__main__":
    main()
