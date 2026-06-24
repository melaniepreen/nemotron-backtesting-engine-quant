"""Real P&L backtester — simulates the actual trading rule net of costs.

The old `stage2_grid.py` optimized forecast error (how closely an MA tracks
price). That is NOT profitability. This module simulates the *actual* entry /
stop-loss / take-profit rule bar-by-bar, subtracts realistic transaction costs,
and reports money metrics (return, win rate, profit factor, Sharpe, drawdown).

Everything here is pure: functions take a featured bars DataFrame and return
metrics. Data sourcing (MT5 vs disk parquet) is the caller's job, so this stays
unit-testable without a broker connection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np
import pandas as pd

from quanthack.agents.stable_expert import ema_forecast, sma_forecast, wma_forecast
from quanthack.config import Settings
from quanthack.risk.stops import compute_stop_levels

Side = Literal["buy", "sell"]
# A side function: given the bar index i, return the trade side to open at the
# close of bar i, using only information available up to and including bar i.
SideFn = Callable[[int], Side | None]


@dataclass
class BacktestMetrics:
    symbol: str
    method: str
    num_trades: int = 0
    win_rate: float = 0.0
    total_return: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    profit_factor: float = 0.0
    sharpe: float = 0.0
    max_drawdown: float = 0.0
    returns: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "symbol": self.symbol,
            "method": self.method,
            "num_trades": self.num_trades,
            "win_rate": round(self.win_rate, 4),
            "total_return": round(self.total_return, 6),
            "avg_win": round(self.avg_win, 6),
            "avg_loss": round(self.avg_loss, 6),
            "profit_factor": round(self.profit_factor, 4),
            "sharpe": round(self.sharpe, 4),
            "max_drawdown": round(self.max_drawdown, 6),
        }


# --------------------------------------------------------------------------
# Signal builders (mirror the live experts, but OOS-correct: only use data
# up to and including the decision bar)
# --------------------------------------------------------------------------

def stable_side_fn(prices: np.ndarray, method: str, k: int, lam: float) -> SideFn:
    """Replicates StableExpert.decide direction logic at each bar."""
    def side_fn(i: int) -> Side | None:
        window = prices[: i + 1].tolist()
        current = prices[i]
        if method == "sma":
            forecast = sma_forecast(window, k)
        elif method == "wma":
            forecast = wma_forecast(window, k)
        else:
            forecast = ema_forecast(window, lam)
        if forecast is None:
            return None
        return "buy" if forecast > current else "sell"

    return side_fn


def momentum_side_fn(prices: np.ndarray, window_size: int) -> SideFn:
    """Replicates VolatileExpert momentum direction (sign of window return)."""
    def side_fn(i: int) -> Side | None:
        if i < window_size:
            return None
        window = prices[i - window_size + 1 : i + 1]
        ret = (window[-1] - window[0]) / window[0]
        if abs(ret) < 1e-6:
            return None
        return "buy" if ret > 0 else "sell"

    return side_fn


# --------------------------------------------------------------------------
# Core simulation
# --------------------------------------------------------------------------

def simulate(
    bars: pd.DataFrame,
    symbol: str,
    side_fn: SideFn,
    settings: Settings,
    cost_price: float,
    max_hold: int = 16,
    warmup: int = 35,
) -> list[float]:
    """Walk forward bar-by-bar, one position at a time, return per-trade fractional P&L.

    Costs are charged once per round trip in price units (`cost_price`).
    SL/TP fills use bar high/low. If both are touched in the same bar we
    assume the stop-loss filled first (conservative).
    """
    closes = bars["close"].to_numpy(dtype=float)
    highs = bars["high"].to_numpy(dtype=float)
    lows = bars["low"].to_numpy(dtype=float)
    atrs = (
        bars["atr"].to_numpy(dtype=float)
        if "atr" in bars.columns
        else np.full(len(closes), np.nan)
    )
    n = len(closes)
    returns: list[float] = []

    i = max(warmup, 1)
    while i < n - 1:
        side = side_fn(i)
        if side is None:
            i += 1
            continue

        entry = closes[i]
        atr_val = atrs[i] if not math.isnan(atrs[i]) else entry * 0.001
        try:
            levels = compute_stop_levels(side, entry, atr_val, symbol, settings)
        except Exception:
            i += 1
            continue
        sl = levels.stop_loss
        tp = levels.take_profit

        exit_price: float | None = None
        exit_idx = min(i + max_hold, n - 1)
        for j in range(i + 1, min(i + 1 + max_hold, n)):
            hi, lo = highs[j], lows[j]
            if side == "buy":
                if lo <= sl:
                    exit_price = sl
                    exit_idx = j
                    break
                if tp is not None and hi >= tp:
                    exit_price = tp
                    exit_idx = j
                    break
            else:
                if hi >= sl:
                    exit_price = sl
                    exit_idx = j
                    break
                if tp is not None and lo <= tp:
                    exit_price = tp
                    exit_idx = j
                    break
        if exit_price is None:
            exit_price = closes[exit_idx]

        gross = (exit_price - entry) if side == "buy" else (entry - exit_price)
        net = gross - cost_price
        returns.append(net / entry if entry else 0.0)

        # No overlapping positions: resume after the bar we exited on.
        i = exit_idx + 1

    return returns


def compute_metrics(symbol: str, method: str, returns: list[float]) -> BacktestMetrics:
    m = BacktestMetrics(symbol=symbol, method=method, returns=returns)
    n = len(returns)
    if n == 0:
        return m
    arr = np.array(returns, dtype=float)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    m.num_trades = n
    m.win_rate = len(wins) / n
    m.total_return = float(arr.sum())
    m.avg_win = float(wins.mean()) if len(wins) else 0.0
    m.avg_loss = float(losses.mean()) if len(losses) else 0.0
    gross_win = float(wins.sum())
    gross_loss = float(-losses.sum())
    m.profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")
    std = float(arr.std())
    m.sharpe = float(arr.mean() / std * math.sqrt(n)) if std > 0 else 0.0
    equity = np.cumsum(arr)
    peak = np.maximum.accumulate(equity)
    m.max_drawdown = float(np.max(peak - equity)) if n else 0.0
    return m


# --------------------------------------------------------------------------
# Grid search with out-of-sample split
# --------------------------------------------------------------------------

K_GRID = [10, 15, 20, 25, 30]
LAM_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.35]
MOMENTUM_WINDOWS = [20, 30, 40]


def _split_index(n: int, train_ratio: float) -> int:
    return int(n * train_ratio)


def backtest_symbol(
    bars: pd.DataFrame,
    symbol: str,
    settings: Settings,
    cost_price: float,
    train_ratio: float = 0.7,
    max_hold: int = 16,
) -> dict:
    """Grid-search each method on the train split (by Sharpe), report OOS metrics.

    Returns a dict with the best method/params and its out-of-sample metrics,
    plus the full per-method OOS table for transparency.
    """
    prices_all = bars["close"].to_numpy(dtype=float)
    n = len(prices_all)
    split = _split_index(n, train_ratio)
    if split < 60 or n - split < 40:
        return {"symbol": symbol, "error": "insufficient_data", "num_bars": n}

    train_bars = bars.iloc[:split].reset_index(drop=True)
    test_bars = bars.iloc[split:].reset_index(drop=True)
    train_prices = train_bars["close"].to_numpy(dtype=float)
    test_prices = test_bars["close"].to_numpy(dtype=float)

    candidates: list[tuple[str, SideFn, SideFn]] = []

    # SMA / WMA over k grid
    for k in K_GRID:
        candidates.append(
            (f"sma_k{k}", stable_side_fn(train_prices, "sma", k, 0.1),
             stable_side_fn(test_prices, "sma", k, 0.1))
        )
        candidates.append(
            (f"wma_k{k}", stable_side_fn(train_prices, "wma", k, 0.1),
             stable_side_fn(test_prices, "wma", k, 0.1))
        )
    # EMA over lambda grid
    for lam in LAM_GRID:
        candidates.append(
            (f"ema_l{lam:.2f}", stable_side_fn(train_prices, "ema", 20, lam),
             stable_side_fn(test_prices, "ema", 20, lam))
        )
    # Momentum (volatile) over window grid
    for w in MOMENTUM_WINDOWS:
        candidates.append(
            (f"momentum_w{w}", momentum_side_fn(train_prices, w),
             momentum_side_fn(test_prices, w))
        )

    best_train_sharpe = -float("inf")
    best_method: str | None = None
    best_test: BacktestMetrics | None = None
    table: list[dict] = []

    for name, train_fn, test_fn in candidates:
        train_returns = simulate(train_bars, symbol, train_fn, settings, cost_price, max_hold)
        train_m = compute_metrics(symbol, name, train_returns)
        test_returns = simulate(test_bars, symbol, test_fn, settings, cost_price, max_hold)
        test_m = compute_metrics(symbol, name, test_returns)
        row = {"method": name, "train_sharpe": round(train_m.sharpe, 4), **test_m.to_dict()}
        table.append(row)
        # Select on TRAIN sharpe; require it traded enough to be meaningful.
        if train_m.num_trades >= 10 and train_m.sharpe > best_train_sharpe:
            best_train_sharpe = train_m.sharpe
            best_method = name
            best_test = test_m

    if best_method is None or best_test is None:
        return {"symbol": symbol, "error": "no_method_traded", "num_bars": n, "table": table}

    return {
        "symbol": symbol,
        "best_method": best_method,
        "train_sharpe": round(best_train_sharpe, 4),
        "oos": best_test.to_dict(),
        "table": sorted(table, key=lambda r: r["sharpe"], reverse=True),
        "cost_price": cost_price,
        "num_bars": n,
    }


def is_validated(oos: dict, min_sharpe: float = 0.0, min_profit_factor: float = 1.0, min_trades: int = 10) -> bool:
    """A combo is validated only if it makes money out-of-sample after costs."""
    return (
        oos.get("num_trades", 0) >= min_trades
        and oos.get("sharpe", 0.0) > min_sharpe
        and oos.get("profit_factor", 0.0) > min_profit_factor
    )
