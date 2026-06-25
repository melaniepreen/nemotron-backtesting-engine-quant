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

from quanthack.backtest.cpcv import cpcv_validate
from quanthack.backtest.deflated_sharpe import deflated_sharpe_ratio, sharpe_per_obs
from quanthack.backtest.mcpt import (
    LAM_GRID,
    benjamini_hochberg,
    strategy_returns,
    validate_symbol,
)
from quanthack.config import Settings, configure_logfire
from quanthack.execution.mt5_client import MT5Client
from quanthack.risk.stops import pip_size

try:
    import logfire
except ImportError:
    logfire = None  # type: ignore[assignment]


class _NullSpan:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _span(name: str, **attrs):
    """Logfire span if available, else a no-op context manager."""
    if logfire is not None:
        return logfire.span(name, **attrs)
    return _NullSpan()

# Donchian is an optional second engine for the offline horse-race. The module is
# not part of the finals build, so import it lazily and degrade gracefully if a
# `--method donchian/both` run is requested without it.
try:
    from quanthack.backtest.donchian_mcpt import (  # type: ignore
        DEFAULT_SMA_REGIME,
        validate_symbol_donchian,
    )
    _DONCHIAN_AVAILABLE = True
except ImportError:
    DEFAULT_SMA_REGIME = 19200  # M15 bars (~200 trading days) — kept for the CLI default
    validate_symbol_donchian = None  # type: ignore[assignment]
    _DONCHIAN_AVAILABLE = False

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
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated symbols (e.g. BTCUSD,EURGBP)")
    parser.add_argument("--method", type=str, default="ema", choices=("ema", "donchian", "both"),
                        help="Validation engine: ema, donchian, or both")
    parser.add_argument("--forex-only", action="store_true", help="FX pairs only")
    parser.add_argument("--crypto-only", action="store_true", help="Crypto only")
    parser.add_argument("--bars", type=int, default=20000, help="Cached M15 bars to pull (when --days is not used)")
    parser.add_argument("--days", type=int, default=365, help="Force-download this many days of M15 history (0 = use cached --bars instead)")
    parser.add_argument("--train", type=int, default=2000, help="Walk-forward training window (bars)")
    parser.add_argument("--step", type=int, default=250, help="Walk-forward step / OOS window (bars)")
    parser.add_argument("--insample-perm", type=int, default=200, help="In-sample permutations")
    parser.add_argument("--wf-perm", type=int, default=100, help="Walk-forward permutations")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance threshold for p-values")
    parser.add_argument("--sma-regime", type=int, default=DEFAULT_SMA_REGIME,
                        help="Donchian SMA regime filter (M15 bars)")
    parser.add_argument("--commission-pips", type=float, default=0.5, help="Commission buffer per round-trip (pips)")
    parser.add_argument("--no-write", action="store_true", help="Report only; do not modify params.json")
    parser.add_argument("--output", type=Path, default=None, help="Report JSON output path")
    parser.add_argument("--finals-gate", dest="finals_gate", action="store_true", default=True,
                        help="Apply the FINALS guards (CPCV P(positive), DSR, PBO, BH-FDR). Default on.")
    parser.add_argument("--no-finals-gate", dest="finals_gate", action="store_false",
                        help="EMA-only legacy gate (in-sample + walk-forward MCPT, net PF>1).")
    args = parser.parse_args()

    if args.method in ("donchian", "both") and not _DONCHIAN_AVAILABLE:
        logger.warning(
            "Donchian engine unavailable (donchian_mcpt module not present) — "
            "falling back to --method ema."
        )
        args.method = "ema"

    settings = Settings.load()
    configure_logfire(settings)

    # FINALS gate thresholds + CPCV settings (offline guards only).
    fcfg = settings.defaults.get("finals", {}) or {}
    gate_cfg = fcfg.get("gate", {}) or {}
    min_prob = float(gate_cfg.get("min_prob_positive_return", 0.80))
    max_pbo = float(gate_cfg.get("max_pbo", 0.10))
    min_dsr = float(gate_cfg.get("min_dsr", 0.5))
    fdr_alpha = float(gate_cfg.get("fdr_alpha", args.alpha))
    vcfg = settings.defaults.get("validation", {}) or {}
    cpcv_groups = int(vcfg.get("cpcv_groups", 8))
    cpcv_test_groups = int(vcfg.get("cpcv_test_groups", 2))
    cpcv_embargo = float(vcfg.get("cpcv_embargo_pct", 0.01))

    if args.symbols:
        symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    elif args.symbol:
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
    # When the finals gate is on, EMA survivors are decided AFTER the loop so the
    # Benjamini-Hochberg FDR can correct across all symbols at once.
    ema_pending: dict = {}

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

        sym_result: dict = {}
        sym_validated: dict = {}

        if args.method in ("ema", "both"):
            with _span("validate_ema", symbol=symbol, num_bars=len(close)):
                result = validate_symbol(
                    close, symbol, cost=cost,
                    train=args.train, step=args.step,
                    insample_perm=args.insample_perm, wf_perm=args.wf_perm,
                    alpha=args.alpha,
                )
            sym_result["ema"] = result.to_dict()

            cpcv_res = None
            dsr_res = None
            if args.finals_gate:
                # Offline guards (NEVER in the live loop): CPCV P(positive) + PBO,
                # and the trial-/non-normality-adjusted Deflated Sharpe Ratio.
                with _span("cpcv", symbol=symbol):
                    cpcv_res = cpcv_validate(
                        close, cost=cost, n_groups=cpcv_groups,
                        test_groups=cpcv_test_groups, embargo_pct=cpcv_embargo,
                    )
                trials = [sharpe_per_obs(strategy_returns(close, lam, cost)) for lam in LAM_GRID]
                best_ret = strategy_returns(close, result.insample_lambda, cost)
                dsr_res = deflated_sharpe_ratio(best_ret, trials)
                sym_result["ema"]["cpcv"] = cpcv_res.to_dict()
                sym_result["ema"]["dsr"] = dsr_res

            flag = "PASS" if result.passed else "reject"
            if args.finals_gate and cpcv_res is not None and dsr_res is not None:
                logger.info(
                    "%-8s EMA lam=%.2f IS pf=%5.2f p=%.3f | WF pf=%5.2f p=%.3f | "
                    "CPCV P+=%.2f PBO=%.2f DSR=%.2f -> %s",
                    symbol, result.insample_lambda, result.insample_pf, result.insample_p,
                    result.wf.get("profit_factor", 0.0), result.wf_p,
                    cpcv_res.prob_positive, cpcv_res.pbo, dsr_res["dsr"], flag,
                )
            else:
                logger.info(
                    "%-8s EMA lam=%.2f  IS pf=%5.2f p=%.3f | WF pf=%5.2f p=%.3f  -> %s",
                    symbol, result.insample_lambda, result.insample_pf, result.insample_p,
                    result.wf.get("profit_factor", 0.0), result.wf_p, flag,
                )

            if args.finals_gate:
                ema_pending[symbol] = {
                    "result": result,
                    "cpcv": cpcv_res,
                    "dsr": dsr_res,
                    "combined_p": max(result.insample_p, result.wf_p),
                }
            elif result.passed:
                sym_validated["ema"] = {
                    "expert": "stable",
                    "method": "ema",
                    "lambda": result.insample_lambda,
                    "insample_pf": round(result.insample_pf, 4),
                    "insample_p": round(result.insample_p, 4),
                    "wf_pf": result.wf.get("profit_factor", 0.0),
                    "wf_p": round(result.wf_p, 4),
                }

        if args.method in ("donchian", "both"):
            open_ = bars["open"].to_numpy(dtype=float)
            high = bars["high"].to_numpy(dtype=float)
            low = bars["low"].to_numpy(dtype=float)
            d_result = validate_symbol_donchian(
                open_, high, low, close, symbol, cost=cost,
                train=args.train, step=args.step,
                insample_perm=args.insample_perm, wf_perm=args.wf_perm,
                alpha=args.alpha, sma_period=args.sma_regime,
            )
            sym_result["donchian"] = d_result.to_dict()
            flag = "PASS" if d_result.passed else "reject"
            logger.info(
                "%-8s DON N=%3d  IS sh=%5.2f p=%.3f | WF sh=%5.2f p=%.3f  -> %s",
                symbol, d_result.insample_lookback, d_result.insample_sharpe, d_result.insample_p,
                d_result.wf.get("sharpe", 0.0), d_result.wf_p, flag,
            )
            if d_result.passed:
                sym_validated["donchian"] = {
                    "expert": "donchian",
                    "method": "donchian",
                    "lookback": d_result.insample_lookback,
                    "sma_regime_period": args.sma_regime,
                    "insample_sharpe": round(d_result.insample_sharpe, 4),
                    "insample_p": round(d_result.insample_p, 4),
                    "wf_sharpe": d_result.wf.get("sharpe", 0.0),
                    "wf_p": round(d_result.wf_p, 4),
                }

        report["symbols"][symbol] = sym_result

        if args.method == "both" and len(sym_validated) > 1:
            ema_wf_sh = sym_result.get("ema", {}).get("walk_forward", {}).get("sharpe", 0.0)
            don_wf_sh = sym_result.get("donchian", {}).get("walk_forward", {}).get("sharpe", 0.0)
            winner = "donchian" if don_wf_sh > ema_wf_sh else "ema"
            validated[symbol] = sym_validated[winner]
            validated[symbol]["horse_race_winner"] = winner
        elif args.method == "both" and sym_validated:
            validated[symbol] = next(iter(sym_validated.values()))
        elif args.method == "donchian" and "donchian" in sym_validated:
            validated[symbol] = sym_validated["donchian"]
        elif args.method == "ema" and "ema" in sym_validated:
            validated[symbol] = sym_validated["ema"]

    if mt5_ok:
        client.shutdown()

    # ---- FINALS gate: Benjamini-Hochberg FDR across symbols + CPCV/PBO/DSR ----
    if args.finals_gate and ema_pending:
        combined_ps = {s: d["combined_p"] for s, d in ema_pending.items()}
        fdr_pass = benjamini_hochberg(combined_ps, alpha=fdr_alpha)
        report["fdr"] = {
            "alpha": fdr_alpha,
            "combined_p": {s: round(p, 4) for s, p in combined_ps.items()},
            "passes_fdr": fdr_pass,
        }
        for sym, d in ema_pending.items():
            r = d["result"]
            cp = d["cpcv"]
            ds = d["dsr"]
            reasons: list[str] = []
            if not r.passed:
                reasons.append(r.reason)
            if not fdr_pass.get(sym, False):
                reasons.append(f"fails BH-FDR (combined p={d['combined_p']:.3f})")
            if cp is None or cp.prob_positive < min_prob:
                reasons.append(f"CPCV P(positive)={getattr(cp, 'prob_positive', 0.0):.2f} < {min_prob}")
            if cp is None or cp.pbo > max_pbo:
                reasons.append(f"PBO={getattr(cp, 'pbo', 1.0):.2f} > {max_pbo}")
            if ds is None or ds["dsr"] <= min_dsr:
                reasons.append(f"DSR={(ds or {}).get('dsr', 0.0):.2f} <= {min_dsr}")

            passed_finals = not reasons
            report["symbols"].setdefault(sym, {}).setdefault("ema", {})["finals_gate"] = {
                "passed": passed_finals,
                "fdr_pass": fdr_pass.get(sym, False),
                "reasons": reasons,
            }
            if passed_finals:
                validated[sym] = {
                    "expert": "stable",
                    "method": "ema",
                    "gate": "finals",
                    "lambda": r.insample_lambda,
                    "insample_pf": round(r.insample_pf, 4),
                    "insample_p": round(r.insample_p, 4),
                    "wf_pf": r.wf.get("profit_factor", 0.0),
                    "wf_p": round(r.wf_p, 4),
                    "cpcv_prob_positive": round(cp.prob_positive, 4),
                    "cpcv_pbo": round(cp.pbo, 4),
                    "dsr": ds["dsr"],
                }

    report["validated"] = validated
    out_dir = settings.root_dir / "data" / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output or (out_dir / f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    gate_label = ("FINALS guards (net PF>1, BH-FDR MCPT, CPCV P+>=%.2f, PBO<%.2f, DSR>%.2f)"
                  % (min_prob, max_pbo, min_dsr)) if args.finals_gate \
        else "legacy 4-stage MCPT (in-sample + walk-forward)"
    print("\n" + "=" * 70)
    print(f"  VALIDATED EDGE — survived {gate_label}")
    print("=" * 70)
    if validated:
        for sym, v in validated.items():
            method = v.get("method", "ema")
            if method == "donchian":
                print(
                    f"  {sym:8s} Donchian N={v.get('lookback', 0):3d}  "
                    f"IS sh={v.get('insample_sharpe', 0):.2f} (p={v.get('insample_p', 0):.3f})  "
                    f"WF sh={v.get('wf_sharpe', 0):.2f} (p={v.get('wf_p', 0):.3f})"
                )
            elif "cpcv_prob_positive" in v:
                print(
                    f"  {sym:8s} EMA lam={v['lambda']:.2f}  "
                    f"IS pf={v['insample_pf']:.2f} (p={v['insample_p']:.3f})  "
                    f"WF pf={v['wf_pf']:.2f} (p={v['wf_p']:.3f})  "
                    f"CPCV P+={v['cpcv_prob_positive']:.2f} PBO={v['cpcv_pbo']:.2f} DSR={v['dsr']:.2f}"
                )
            else:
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
