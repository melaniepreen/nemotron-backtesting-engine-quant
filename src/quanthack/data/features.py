"""Feature engineering for regime detection and risk."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_returns(close: pd.Series) -> pd.Series:
    return close.pct_change()


def rolling_volatility(close: pd.Series, window: int = 20) -> pd.Series:
    returns = compute_returns(close)
    return returns.rolling(window=window, min_periods=window).std()


def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def trend_slope(close: pd.Series, short: int = 12, long: int = 26) -> pd.Series:
    short_ema = ema(close, short)
    long_ema = ema(close, long)
    return short_ema - long_ema


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    tr = true_range(high, low, close)
    return tr.rolling(window=period, min_periods=period).mean()


def add_features(
    df: pd.DataFrame,
    vol_window: int = 20,
    atr_period: int = 14,
    ema_short: int = 12,
    ema_long: int = 26,
) -> pd.DataFrame:
    out = df.copy()
    out["rolling_vol"] = rolling_volatility(out["close"], vol_window)
    out["trend_slope"] = trend_slope(out["close"], ema_short, ema_long)
    out["atr"] = atr(out["high"], out["low"], out["close"], atr_period)
    return out


def vol_percentile_threshold(series: pd.Series, percentile: float = 70.0) -> float:
    clean = series.dropna()
    if clean.empty:
        return 0.0
    return float(np.percentile(clean, percentile))
