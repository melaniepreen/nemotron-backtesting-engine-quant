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

Fast / Northflank (history cache, EMA-only, parallel symbols):
    $env:PYTHONUTF8=1; python scripts/run_validation.py --fast --days 0
    bash scripts/run_validation_northflank.sh

History windows (defaults): EMA uses the trailing 3 calendar years; visibility-geometric
uses the trailing 5 years. Walk-forward train/step are separate (--train-years / --step-years).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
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
    bars_per_year_m15,
    resolve_walk_forward_bars,
    strategy_returns,
    validate_symbol,
)
from quanthack.backtest.visibility_mcpt import (
    _grid as vg_grid,
    cpcv_validate_visibility,
    strategy_returns as vg_strategy_returns,
    validate_symbol_visibility,
)
from quanthack.config import Settings, configure_logfire
from quanthack.execution.mt5_client import MT5Client
from quanthack.risk.stops import pip_size


def _horse_race_score(entry: dict) -> tuple[float, float]:
    return (float(entry.get("wf_pf", 0)), float(entry.get("cpcv_prob_positive", 0)))


def _finals_reasons(
    mcpt_passed: bool,
    mcpt_reason: str,
    fdr_ok: bool,
    combined_p: float,
    cpcv_res,
    dsr_res: dict | None,
    min_prob: float,
    max_pbo: float,
    min_dsr: float,
) -> list[str]:
    reasons: list[str] = []
    if not mcpt_passed:
        reasons.append(mcpt_reason)
    if not fdr_ok:
        reasons.append(f"fails BH-FDR (combined p={combined_p:.3f})")
    if cpcv_res is None or cpcv_res.prob_positive < min_prob:
        reasons.append(f"CPCV P(positive)={getattr(cpcv_res, 'prob_positive', 0.0):.2f} < {min_prob}")
    if cpcv_res is None or cpcv_res.pbo > max_pbo:
        reasons.append(f"PBO={getattr(cpcv_res, 'pbo', 1.0):.2f} > {max_pbo}")
    if dsr_res is None or dsr_res.get("dsr", 0) <= min_dsr:
        reasons.append(f"DSR={(dsr_res or {}).get('dsr', 0.0):.2f} <= {min_dsr}")
    return reasons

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


def resolve_history_dir() -> Path:
    """Parquet cache: repo data/history, or Northflank volume mounts (/app vs /workspace)."""
    override = os.environ.get("QUANTHACK_HISTORY_DIR")
    if override:
        return Path(override)
    default = ROOT / "data" / "history"
    for candidate in (default, Path("/app/data/history"), Path("/workspace/data/history")):
        if any(candidate.glob("*_m15.parquet")):
            return candidate
    return default


def _count_history_parquets(history_dir: Path) -> int:
    return len(list(history_dir.glob("*_m15.parquet")))


def bars_from_history(settings: Settings, symbol: str) -> pd.DataFrame | None:
    """Deep M15 history imported by import_histdata.py / import_crypto_ccxt.py."""
    history_dir = resolve_history_dir()
    try:
        from quanthack.data.loader import load_m15_history

        return load_m15_history(history_dir, symbol, defaults=settings.defaults)
    except FileNotFoundError:
        logger.debug("No parquet for %s at %s", symbol, history_dir / f"{symbol}_m15.parquet")
        return None
    except Exception as exc:
        logger.warning("Failed to load history for %s: %s", symbol, exc)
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


def _trim_close(close: np.ndarray, max_bars: int | None) -> np.ndarray:
    if max_bars and len(close) > max_bars:
        return close[-max_bars:]
    return close


def _resolve_history_bars(
    symbol: str,
    history_years: float | None,
    max_bars_override: int | None,
    *,
    crypto_symbols: frozenset[str] | set[str],
) -> int | None:
    """Trailing M15 bar cap from calendar years, or an explicit --max-bars override."""
    if max_bars_override is not None:
        return max_bars_override
    if history_years is None:
        return None
    return max(1, int(history_years * bars_per_year_m15(symbol, crypto_symbols=crypto_symbols)))


@dataclass
class _SymbolOutcome:
    symbol: str
    sym_result: dict
    ema_pending: dict | None
    vg_pending: dict | None
    sym_validated: dict
    num_bars: int
    source: str
    error: str | None = None


def _load_bars_for_symbol(
    symbol: str,
    settings: Settings,
    *,
    mt5_ok: bool,
    client: MT5Client | None,
    bars_count: int,
    days: int | None,
) -> tuple[pd.DataFrame | None, str]:
    bars = bars_from_history(settings, symbol)
    source = "history-cache"
    if bars is None and mt5_ok and client is not None:
        bars = bars_from_mt5(client, symbol, bars_count, days)
        source = "mt5"
    if bars is None:
        bars = bars_from_disk(settings, symbol)
        source = "training-parquet"
    return bars, source


def _validate_single_symbol(
    symbol: str,
    bars: pd.DataFrame,
    source: str,
    cost: float,
    *,
    run_ema: bool,
    run_vg: bool,
    method: str,
    train: int,
    step: int,
    insample_perm: int,
    wf_perm: int,
    alpha: float,
    finals_gate: bool,
    cpcv_groups: int,
    cpcv_test_groups: int,
    cpcv_embargo: float,
    sma_regime: int,
    ema_max_bars: int | None,
    vg_max_bars: int | None,
) -> _SymbolOutcome:
    close_full = bars["close"].to_numpy(dtype=float)
    min_bars = train + 2 * step

    sym_result: dict = {}
    sym_validated: dict = {}
    ema_pending: dict | None = None
    vg_pending: dict | None = None
    bars_used = 0

    if run_ema:
        close_ema = _trim_close(close_full, ema_max_bars)
        bars_used = max(bars_used, len(close_ema))
        if len(close_ema) < min_bars:
            sym_result["ema"] = {
                "error": "insufficient_data",
                "num_bars": len(close_ema),
                "history_bars_cap": ema_max_bars,
            }
        else:
            result = validate_symbol(
                close_ema, symbol, cost=cost,
                train=train, step=step,
                insample_perm=insample_perm, wf_perm=wf_perm,
                alpha=alpha,
            )
            sym_result["ema"] = result.to_dict()

            cpcv_res = None
            dsr_res = None
            if finals_gate:
                cpcv_res = cpcv_validate(
                    close_ema, cost=cost, n_groups=cpcv_groups,
                    test_groups=cpcv_test_groups, embargo_pct=cpcv_embargo,
                )
                trials = [
                    sharpe_per_obs(strategy_returns(close_ema, lam, cost)) for lam in LAM_GRID
                ]
                best_ret = strategy_returns(close_ema, result.insample_lambda, cost)
                dsr_res = deflated_sharpe_ratio(best_ret, trials)
                sym_result["ema"]["cpcv"] = cpcv_res.to_dict()
                sym_result["ema"]["dsr"] = dsr_res

            if finals_gate:
                ema_pending = {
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

    if run_vg:
        close_vg = _trim_close(close_full, vg_max_bars)
        bars_used = max(bars_used, len(close_vg))
        if len(close_vg) < min_bars:
            sym_result["visibility_geometric"] = {
                "error": "insufficient_data",
                "num_bars": len(close_vg),
                "history_bars_cap": vg_max_bars,
            }
        else:
            v_result = validate_symbol_visibility(
                close_vg, symbol, cost=cost,
                train=train, step=step,
                insample_perm=min(50, insample_perm),
                wf_perm=min(30, wf_perm),
                alpha=alpha,
            )
            sym_result["visibility_geometric"] = v_result.to_dict()

            v_cpcv = None
            v_dsr = None
            if finals_gate:
                v_cpcv = cpcv_validate_visibility(
                    close_vg, cost=cost, n_groups=cpcv_groups,
                    test_groups=cpcv_test_groups, embargo_pct=cpcv_embargo,
                )
                v_trials = [
                    sharpe_per_obs(vg_strategy_returns(close_vg, w, t, cost))
                    for w, t in vg_grid()
                ]
                v_best = vg_strategy_returns(
                    close_vg, v_result.insample_window, v_result.insample_threshold, cost,
                )
                v_dsr = deflated_sharpe_ratio(v_best, v_trials)
                sym_result["visibility_geometric"]["cpcv"] = v_cpcv.to_dict()
                sym_result["visibility_geometric"]["dsr"] = v_dsr

            if finals_gate:
                vg_pending = {
                    "result": v_result,
                    "cpcv": v_cpcv,
                    "dsr": v_dsr,
                    "combined_p": max(v_result.insample_p, v_result.wf_p),
                }
            elif v_result.passed:
                sym_validated["visibility_geometric"] = {
                    "expert": "visibility",
                    "method": "visibility_geometric",
                    "window": v_result.insample_window,
                    "threshold": v_result.insample_threshold,
                    "insample_pf": round(v_result.insample_pf, 4),
                    "insample_p": round(v_result.insample_p, 4),
                    "wf_pf": v_result.wf.get("profit_factor", 0.0),
                    "wf_p": round(v_result.wf_p, 4),
                }

    if method == "donchian" and validate_symbol_donchian is not None:
        donchian_cap = vg_max_bars or ema_max_bars
        open_ = bars["open"].to_numpy(dtype=float)
        high = bars["high"].to_numpy(dtype=float)
        low = bars["low"].to_numpy(dtype=float)
        close_d = _trim_close(close_full, donchian_cap)
        if donchian_cap and len(open_) > donchian_cap:
            open_ = open_[-donchian_cap:]
            high = high[-donchian_cap:]
            low = low[-donchian_cap:]
        d_result = validate_symbol_donchian(
            open_, high, low, close_d, symbol, cost=cost,
            train=train, step=step,
            insample_perm=insample_perm, wf_perm=wf_perm,
            alpha=alpha, sma_period=sma_regime,
        )
        sym_result["donchian"] = d_result.to_dict()
        if d_result.passed:
            sym_validated["donchian"] = {
                "expert": "donchian",
                "method": "donchian",
                "lookback": d_result.insample_lookback,
                "sma_regime_period": sma_regime,
                "insample_sharpe": round(d_result.insample_sharpe, 4),
                "insample_p": round(d_result.insample_p, 4),
                "wf_sharpe": d_result.wf.get("sharpe", 0.0),
                "wf_p": round(d_result.wf_p, 4),
            }

    return _SymbolOutcome(
        symbol, sym_result, ema_pending, vg_pending, sym_validated,
        bars_used or len(close_full), source,
    )


def _log_symbol_outcome(
    outcome: _SymbolOutcome,
    *,
    run_ema: bool,
    run_vg: bool,
    finals_gate: bool,
) -> None:
    symbol = outcome.symbol
    if outcome.error:
        logger.warning("%s: %s, skipping", symbol, outcome.error)
        return
    logger.info("%s: %d bars from %s", symbol, outcome.num_bars, outcome.source)
    sym_result = outcome.sym_result

    if run_ema and "ema" in sym_result:
        ema = sym_result["ema"]
        if ema.get("error") == "insufficient_data":
            logger.warning(
                "%-8s EMA: insufficient data (%d bars, cap=%s)",
                symbol, ema.get("num_bars", 0), ema.get("history_bars_cap"),
            )
        else:
            result_passed = ema.get("passed", False)
            flag = "PASS" if result_passed else "reject"
            if finals_gate and "cpcv" in ema and "dsr" in ema:
                cp = ema["cpcv"]
                ds = ema["dsr"]
                wf = ema.get("walk_forward", {})
                logger.info(
                    "%-8s EMA lam=%.2f IS pf=%5.2f p=%.3f | WF pf=%5.2f p=%.3f | "
                    "CPCV P+=%.2f PBO=%.2f DSR=%.2f -> %s",
                    symbol, ema["insample_lambda"], ema["insample_pf"], ema["insample_p"],
                    wf.get("profit_factor", 0.0), ema["wf_p"],
                    cp["prob_positive"], cp["pbo"], ds["dsr"], flag,
                )
            else:
                wf = ema.get("walk_forward", {})
                logger.info(
                    "%-8s EMA lam=%.2f  IS pf=%5.2f p=%.3f | WF pf=%5.2f p=%.3f  -> %s",
                    symbol, ema["insample_lambda"], ema["insample_pf"], ema["insample_p"],
                    wf.get("profit_factor", 0.0), ema["wf_p"], flag,
                )

    if run_vg and "visibility_geometric" in sym_result:
        vg = sym_result["visibility_geometric"]
        if vg.get("error") == "insufficient_data":
            logger.warning(
                "%-8s VG: insufficient data (%d bars, cap=%s)",
                symbol, vg.get("num_bars", 0), vg.get("history_bars_cap"),
            )
        else:
            v_flag = "PASS" if vg.get("passed", False) else "reject"
            wf = vg.get("walk_forward", {})
            if finals_gate and "cpcv" in vg and "dsr" in vg:
                cp, ds = vg["cpcv"], vg["dsr"]
                logger.info(
                    "%-8s VG  w=%3d t=%.2f IS pf=%5.2f p=%.3f | WF pf=%5.2f p=%.3f | "
                    "CPCV P+=%.2f PBO=%.2f DSR=%.2f -> %s",
                    symbol, vg["insample_window"], vg["insample_threshold"],
                    vg["insample_pf"], vg["insample_p"],
                    wf.get("profit_factor", 0.0), vg["wf_p"],
                    cp["prob_positive"], cp["pbo"], ds["dsr"], v_flag,
                )
            else:
                logger.info(
                    "%-8s VG  w=%3d t=%.2f  IS pf=%5.2f p=%.3f | WF pf=%5.2f p=%.3f  -> %s",
                    symbol, vg["insample_window"], vg["insample_threshold"],
                    vg["insample_pf"], vg["insample_p"],
                    wf.get("profit_factor", 0.0), vg["wf_p"], v_flag,
                )

    if "donchian" in sym_result:
        d = sym_result["donchian"]
        flag = "PASS" if d.get("passed", False) else "reject"
        wf = d.get("walk_forward", {})
        logger.info(
            "%-8s DON N=%3d  IS sh=%5.2f p=%.3f | WF sh=%5.2f p=%.3f  -> %s",
            symbol, d.get("insample_lookback", 0), d.get("insample_sharpe", 0.0),
            d.get("insample_p", 0.0), wf.get("sharpe", 0.0), d.get("wf_p", 0.0), flag,
        )


def _merge_legacy_validated(
    validated: dict,
    symbol: str,
    sym_validated: dict,
    method: str,
    finals_gate: bool,
) -> None:
    if finals_gate:
        return
    if method == "both" and len(sym_validated) > 1:
        winner = max(sym_validated, key=lambda m: sym_validated[m].get("wf_pf", 0))
        validated[symbol] = sym_validated[winner]
        validated[symbol]["horse_race_winner"] = winner
    elif sym_validated:
        validated[symbol] = next(iter(sym_validated.values()))
    elif method == "donchian" and "donchian" in sym_validated:
        validated[symbol] = sym_validated["donchian"]
    elif method == "ema" and "ema" in sym_validated:
        validated[symbol] = sym_validated["ema"]
    elif method == "visibility_geometric" and "visibility_geometric" in sym_validated:
        validated[symbol] = sym_validated["visibility_geometric"]


def _symbol_worker(payload: dict) -> _SymbolOutcome:
    """ProcessPool entry point — loads bars from disk, no MT5."""
    settings = Settings.load()
    symbol = payload["symbol"]
    train, step = resolve_walk_forward_bars(
        symbol,
        train_years=payload["train_years"],
        step_years=payload["step_years"],
        train_bars=payload.get("train_bars"),
        step_bars=payload.get("step_bars"),
        crypto_symbols=frozenset(settings.crypto),
    )
    bars, source = _load_bars_for_symbol(
        symbol, settings,
        mt5_ok=False, client=None,
        bars_count=payload["bars_count"],
        days=None,
    )
    if bars is None or len(bars) < train + 2 * step:
        n = 0 if bars is None else len(bars)
        return _SymbolOutcome(
            symbol, {"error": "insufficient_data", "num_bars": n},
            None, None, {}, n, source or "none",
            error=f"insufficient_data ({n} bars)",
        )
    cost = 1.5 * pip_size(symbol)
    crypto = frozenset(settings.crypto)
    ema_max = _resolve_history_bars(
        symbol, payload.get("ema_history_years"), payload.get("max_bars"),
        crypto_symbols=crypto,
    )
    vg_max = _resolve_history_bars(
        symbol, payload.get("vg_history_years"), payload.get("max_bars"),
        crypto_symbols=crypto,
    )
    return _validate_single_symbol(
        symbol, bars, source, cost,
        run_ema=payload["run_ema"],
        run_vg=payload["run_vg"],
        method=payload["method"],
        train=train,
        step=step,
        insample_perm=payload["insample_perm"],
        wf_perm=payload["wf_perm"],
        alpha=payload["alpha"],
        finals_gate=payload["finals_gate"],
        cpcv_groups=payload["cpcv_groups"],
        cpcv_test_groups=payload["cpcv_test_groups"],
        cpcv_embargo=payload["cpcv_embargo"],
        sma_regime=payload["sma_regime"],
        ema_max_bars=ema_max,
        vg_max_bars=vg_max,
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="4-stage MCPT strategy validation")
    parser.add_argument("--symbol", type=str, default=None, help="Validate one symbol only")
    parser.add_argument("--symbols", type=str, default=None, help="Comma-separated symbols (e.g. BTCUSD,EURGBP)")
    parser.add_argument("--method", type=str, default="both",
                        choices=("ema", "visibility_geometric", "both", "donchian"),
                        help="Strategy bucket(s): ema, visibility_geometric, both (horse-race), or legacy donchian")
    parser.add_argument("--forex-only", action="store_true", help="FX pairs only")
    parser.add_argument("--crypto-only", action="store_true", help="Crypto only")
    parser.add_argument("--bars", type=int, default=20000, help="Cached M15 bars to pull (when --days is not used)")
    parser.add_argument("--days", type=int, default=365, help="Force-download this many days of M15 history (0 = use cached --bars instead)")
    parser.add_argument(
        "--train-years", type=float, default=1.0,
        help="Walk-forward training window in calendar years (default 1.0; ~24k FX bars, ~35k crypto bars)",
    )
    parser.add_argument(
        "--step-years", type=float, default=0.25,
        help="Walk-forward OOS step in calendar years (default 0.25 = ~3 months)",
    )
    parser.add_argument(
        "--train", type=int, default=None,
        help="Override training window in M15 bars (ignores --train-years when set)",
    )
    parser.add_argument(
        "--step", type=int, default=None,
        help="Override OOS step in M15 bars (ignores --step-years when set)",
    )
    parser.add_argument(
        "--ema-history-years", type=float, default=3.0,
        help="Trailing M15 history for EMA validation (default 3 calendar years)",
    )
    parser.add_argument(
        "--vg-history-years", type=float, default=5.0,
        help="Trailing M15 history for visibility-geometric validation (default 5 calendar years)",
    )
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
    parser.add_argument("--no-pre-live-report", action="store_true",
                        help="Skip Nemotron/local pre-live briefing (JSON+PDF) after validation.")
    parser.add_argument("--fast", action="store_true",
                        help="Speed preset: EMA-only, 50/25 permutations, 3yr EMA history, "
                             "parallel symbols, skip MT5 + pre-live LLM report.")
    parser.add_argument("--max-bars", type=int, default=None,
                        help="Override trailing bar cap for both strategies "
                             "(ignores --ema-history-years / --vg-history-years).")
    parser.add_argument("--no-mt5", action="store_true",
                        help="Never connect to MT5 (use history/parquet + pip cost estimate). "
                             "Auto-enabled with --days 0.")
    parser.add_argument("--jobs", type=int, default=1,
                        help="Parallel symbol workers (default 1; --fast sets to CPU count).")
    args = parser.parse_args()

    if args.fast:
        args.method = "ema"
        args.insample_perm = min(args.insample_perm, 50)
        args.wf_perm = min(args.wf_perm, 25)
        args.no_pre_live_report = True
        if args.jobs == 1:
            args.jobs = max(1, os.cpu_count() or 1)
        args.no_mt5 = True
        if args.days != 0:
            args.days = 0
        logger.info(
            "Fast mode: method=ema, perm=%d/%d, ema_history=%.1f yr, jobs=%d, no MT5",
            args.insample_perm, args.wf_perm, args.ema_history_years, args.jobs,
        )

    if args.method == "donchian" and not _DONCHIAN_AVAILABLE:
        logger.warning("Donchian engine unavailable — use ema, visibility_geometric, or both.")
        args.method = "both"

    run_ema = args.method in ("ema", "both")
    run_vg = args.method in ("visibility_geometric", "both")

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
    skip_mt5 = args.no_mt5 or args.days == 0

    client = MT5Client(settings)
    mt5_ok = False
    if skip_mt5:
        hist_dir = resolve_history_dir()
        n_hist = _count_history_parquets(hist_dir)
        logger.info(
            "MT5 skipped — using history/parquet + pip cost estimate "
            "(dir=%s, %d parquet file(s))",
            hist_dir, n_hist,
        )
        if n_hist == 0:
            logger.error(
                "No *_m15.parquet in %s. Run the upload-help job, mount volume at "
                "/app/data/history, then: northflank upload job file --job upload-help "
                "--localPath data/history/ --remotePath /app/data/history/",
                hist_dir,
            )
    else:
        try:
            client.initialize()
            mt5_ok = True
            if days:
                logger.info("MT5 connected — force-downloading %d days of M15 history per symbol", days)
            else:
                logger.info("MT5 connected — sourcing %d cached bars per symbol", args.bars)
        except Exception as exc:
            logger.warning("MT5 unavailable (%s) — will try disk parquet", exc)

    crypto_set = frozenset(settings.crypto)
    wf_example = resolve_walk_forward_bars(
        symbols[0] if symbols else "EURUSD",
        train_years=args.train_years,
        step_years=args.step_years,
        train_bars=args.train,
        step_bars=args.step,
        crypto_symbols=crypto_set,
    )
    logger.info(
        "Walk-forward windows: train=%.2f yr, step=%.2f yr (example %s: %d train / %d OOS bars)",
        args.train_years, args.step_years, symbols[0] if symbols else "EURUSD",
        wf_example[0], wf_example[1],
    )
    example_sym = symbols[0] if symbols else "EURUSD"
    ema_hist_example = _resolve_history_bars(
        example_sym, args.ema_history_years, args.max_bars, crypto_symbols=crypto_set,
    )
    vg_hist_example = _resolve_history_bars(
        example_sym, args.vg_history_years, args.max_bars, crypto_symbols=crypto_set,
    )
    logger.info(
        "History windows: EMA=%.1f yr (%s bars), VG=%.1f yr (%s bars) on %s%s",
        args.ema_history_years, ema_hist_example, args.vg_history_years, vg_hist_example,
        example_sym,
        " (--max-bars override)" if args.max_bars else "",
    )

    report: dict = {"generated": datetime.now().isoformat(), "config": vars(args), "symbols": {}}
    validated: dict = {}
    ema_pending: dict = {}
    vg_pending: dict = {}

    use_parallel = args.jobs > 1 and skip_mt5
    if use_parallel:
        logger.info("Validating %d symbol(s) with %d parallel workers", len(symbols), args.jobs)
        worker_payload = {
            "bars_count": args.bars,
            "run_ema": run_ema,
            "run_vg": run_vg,
            "method": args.method,
            "train_years": args.train_years,
            "step_years": args.step_years,
            "train_bars": args.train,
            "step_bars": args.step,
            "insample_perm": args.insample_perm,
            "wf_perm": args.wf_perm,
            "alpha": args.alpha,
            "finals_gate": args.finals_gate,
            "cpcv_groups": cpcv_groups,
            "cpcv_test_groups": cpcv_test_groups,
            "cpcv_embargo": cpcv_embargo,
            "sma_regime": args.sma_regime,
            "ema_history_years": args.ema_history_years,
            "vg_history_years": args.vg_history_years,
            "max_bars": args.max_bars,
            "commission_pips": args.commission_pips,
        }
        outcomes: list[_SymbolOutcome] = []
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {
                pool.submit(_symbol_worker, {**worker_payload, "symbol": sym}): sym
                for sym in symbols
            }
            for fut in as_completed(futures):
                outcomes.append(fut.result())
        outcomes.sort(key=lambda o: symbols.index(o.symbol))
        for outcome in outcomes:
            if outcome.error:
                report["symbols"][outcome.symbol] = outcome.sym_result
                _log_symbol_outcome(outcome, run_ema=run_ema, run_vg=run_vg, finals_gate=args.finals_gate)
                continue
            report["symbols"][outcome.symbol] = outcome.sym_result
            _log_symbol_outcome(outcome, run_ema=run_ema, run_vg=run_vg, finals_gate=args.finals_gate)
            if outcome.ema_pending:
                ema_pending[outcome.symbol] = outcome.ema_pending
            if outcome.vg_pending:
                vg_pending[outcome.symbol] = outcome.vg_pending
            _merge_legacy_validated(
                validated, outcome.symbol, outcome.sym_validated, args.method, args.finals_gate,
            )
    else:
        if args.jobs > 1 and not skip_mt5:
            logger.warning("--jobs ignored unless --no-mt5 or --days 0 (MT5 is single-process)")

        for symbol in symbols:
            train, step = resolve_walk_forward_bars(
                symbol,
                train_years=args.train_years,
                step_years=args.step_years,
                train_bars=args.train,
                step_bars=args.step,
                crypto_symbols=crypto_set,
            )
            bars, source = _load_bars_for_symbol(
                symbol, settings,
                mt5_ok=mt5_ok, client=client if mt5_ok else None,
                bars_count=args.bars, days=days,
            )
            if bars is None or len(bars) < train + 2 * step:
                n = 0 if bars is None else len(bars)
                logger.warning(
                    "%s: insufficient data (%d bars, need >= %d), skipping",
                    symbol, n, train + 2 * step,
                )
                report["symbols"][symbol] = {
                    "error": "insufficient_data",
                    "num_bars": n,
                    "train_bars": train,
                    "step_bars": step,
                }
                continue

            cost = cost_in_log_units(client, symbol, args.commission_pips) if mt5_ok else (
                1.5 * pip_size(symbol)
            )
            ema_max = _resolve_history_bars(
                symbol, args.ema_history_years, args.max_bars, crypto_symbols=crypto_set,
            )
            vg_max = _resolve_history_bars(
                symbol, args.vg_history_years, args.max_bars, crypto_symbols=crypto_set,
            )
            outcome = _validate_single_symbol(
                symbol, bars, source, cost,
                run_ema=run_ema, run_vg=run_vg, method=args.method,
                train=train, step=step,
                insample_perm=args.insample_perm, wf_perm=args.wf_perm,
                alpha=args.alpha, finals_gate=args.finals_gate,
                cpcv_groups=cpcv_groups, cpcv_test_groups=cpcv_test_groups,
                cpcv_embargo=cpcv_embargo, sma_regime=args.sma_regime,
                ema_max_bars=ema_max,
                vg_max_bars=vg_max,
            )
            report["symbols"][symbol] = outcome.sym_result
            _log_symbol_outcome(outcome, run_ema=run_ema, run_vg=run_vg, finals_gate=args.finals_gate)
            if outcome.ema_pending:
                ema_pending[symbol] = outcome.ema_pending
            if outcome.vg_pending:
                vg_pending[symbol] = outcome.vg_pending
            _merge_legacy_validated(
                validated, symbol, outcome.sym_validated, args.method, args.finals_gate,
            )

    if mt5_ok:
        client.shutdown()

    # ---- FINALS gate: BH-FDR per bucket + horse-race winner per symbol ----
    if args.finals_gate and (ema_pending or vg_pending):
        report["fdr"] = {}
        finalists: dict[str, dict[str, dict]] = {}  # symbol -> method -> validated entry

        if ema_pending:
            ema_ps = {s: d["combined_p"] for s, d in ema_pending.items()}
            ema_fdr = benjamini_hochberg(ema_ps, alpha=fdr_alpha)
            report["fdr"]["ema"] = {
                "alpha": fdr_alpha,
                "combined_p": {s: round(p, 4) for s, p in ema_ps.items()},
                "passes_fdr": ema_fdr,
            }
            for sym, d in ema_pending.items():
                r = d["result"]
                reasons = _finals_reasons(
                    r.passed, r.reason, ema_fdr.get(sym, False), d["combined_p"],
                    d["cpcv"], d["dsr"], min_prob, max_pbo, min_dsr,
                )
                passed = not reasons
                report["symbols"].setdefault(sym, {}).setdefault("ema", {})["finals_gate"] = {
                    "passed": passed, "fdr_pass": ema_fdr.get(sym, False), "reasons": reasons,
                }
                if passed:
                    cp, ds = d["cpcv"], d["dsr"]
                    finalists.setdefault(sym, {})["ema"] = {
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

        if vg_pending:
            vg_ps = {s: d["combined_p"] for s, d in vg_pending.items()}
            vg_fdr = benjamini_hochberg(vg_ps, alpha=fdr_alpha)
            report["fdr"]["visibility_geometric"] = {
                "alpha": fdr_alpha,
                "combined_p": {s: round(p, 4) for s, p in vg_ps.items()},
                "passes_fdr": vg_fdr,
            }
            for sym, d in vg_pending.items():
                r = d["result"]
                reasons = _finals_reasons(
                    r.passed, r.reason, vg_fdr.get(sym, False), d["combined_p"],
                    d["cpcv"], d["dsr"], min_prob, max_pbo, min_dsr,
                )
                passed = not reasons
                report["symbols"].setdefault(sym, {}).setdefault("visibility_geometric", {})["finals_gate"] = {
                    "passed": passed, "fdr_pass": vg_fdr.get(sym, False), "reasons": reasons,
                }
                if passed:
                    cp, ds = d["cpcv"], d["dsr"]
                    finalists.setdefault(sym, {})["visibility_geometric"] = {
                        "expert": "visibility",
                        "method": "visibility_geometric",
                        "gate": "finals",
                        "window": r.insample_window,
                        "threshold": r.insample_threshold,
                        "insample_pf": round(r.insample_pf, 4),
                        "insample_p": round(r.insample_p, 4),
                        "wf_pf": r.wf.get("profit_factor", 0.0),
                        "wf_p": round(r.wf_p, 4),
                        "cpcv_prob_positive": round(cp.prob_positive, 4),
                        "cpcv_pbo": round(cp.pbo, 4),
                        "dsr": ds["dsr"],
                    }

        for sym, methods in finalists.items():
            if len(methods) == 1:
                validated[sym] = next(iter(methods.values()))
            else:
                winner = max(methods, key=lambda m: _horse_race_score(methods[m]))
                validated[sym] = methods[winner]
                validated[sym]["horse_race_winner"] = winner

    report["validated"] = validated
    out_dir = settings.root_dir / "data" / "backtests"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.output or (out_dir / f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    from quanthack.telemetry.validation import emit_validation_summary

    emit_validation_summary(report, validated)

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
            elif v.get("method") == "visibility_geometric":
                print(
                    f"  {sym:8s} VG  w={v.get('window', 0):3d} t={v.get('threshold', 0):.2f}  "
                    f"IS pf={v.get('insample_pf', 0):.2f} (p={v.get('insample_p', 0):.3f})  "
                    f"WF pf={v.get('wf_pf', 0):.2f} (p={v.get('wf_p', 0):.3f})  "
                    f"CPCV P+={v.get('cpcv_prob_positive', 0):.2f} "
                    f"[winner={v.get('horse_race_winner', v.get('method'))}]"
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

    # Pre-live briefing: Nemotron narrates gate KPIs (sailing metaphor) for leadership.
    # Strategy selection stays algorithmic — the LLM does NOT pick params or trades.
    if not args.no_pre_live_report:
        try:
            from quanthack.feedback.validation_report import write_pre_live_briefing

            params_path = settings.root_dir / "config" / "params.json"
            json_brief, pdf_brief = write_pre_live_briefing(
                report, out_dir, params_path if params_path.exists() else None,
            )
            print(f"  Pre-live briefing JSON: {json_brief}")
            if pdf_brief:
                print(f"  Pre-live briefing PDF/MD: {pdf_brief}")
        except Exception as exc:
            logger.warning("Pre-live briefing skipped: %s", exc)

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
