"""One-sided moving average stable expert for FX."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from quanthack.config import Settings
from quanthack.risk.stops import build_order_intent
from quanthack.schemas import OrderIntent


def sma_forecast(prices: list[float], k: int) -> float | None:
    if len(prices) < k:
        return None
    return float(np.mean(prices[-k:]))


def wma_forecast(prices: list[float], k: int) -> float | None:
    if len(prices) < k:
        return None
    weights = np.arange(1, k + 1, dtype=float)
    weights /= weights.sum()
    return float(np.dot(prices[-k:], weights))


def ema_forecast(prices: list[float], lam: float) -> float | None:
    if len(prices) < 2:
        return None
    alpha = lam
    ema_val = prices[0]
    for p in prices[1:]:
        ema_val = alpha * p + (1 - alpha) * ema_val
    return float(ema_val)


Method = Literal["sma", "wma", "ema"]


class StableExpert:
    """Hyndman one-sided MA expert — no centered/double MAs."""

    def __init__(self, settings: Settings):
        self.settings = settings
        round_methods = settings.defaults.get("round_methods", {1: "sma", 2: "wma", 3: "ema"})
        self.round_methods = {int(k): v for k, v in round_methods.items()}

    def method_for_round(self, round_num: int, symbol: str) -> Method:
        p = self.params_for_symbol(symbol)
        if round_num == 1 and "round1_method" in p:
            return p["round1_method"]  # type: ignore[return-value]
        return self.round_methods.get(round_num, "sma")  # type: ignore[return-value]

    def params_for_symbol(self, symbol: str) -> dict:
        return self.settings.params.get("stable_expert", {}).get(symbol, {})

    def forecast(
        self,
        prices: list[float],
        symbol: str,
        round_num: int,
        method_override: str | None = None,
        k_override: int | None = None,
        lam_override: float | None = None,
    ) -> tuple[float | None, str]:
        method = method_override or self.method_for_round(round_num, symbol)
        p = self.params_for_symbol(symbol)
        k = int(k_override if k_override is not None else p.get("k", self.settings.defaults.get("sma_k_default", 20)))
        lam = float(lam_override if lam_override is not None else p.get("lambda", 0.10))

        if method == "sma":
            return sma_forecast(prices, k), f"SMA_k{k}"
        if method == "wma":
            return wma_forecast(prices, k), f"WMA_k{k}"
        return ema_forecast(prices, lam), f"EMA_lambda_{lam:.2f}"

    def decide(
        self,
        symbol: str,
        bars: pd.DataFrame,
        round_num: int,
        size: float,
        regime: str = "stable",
        stop_level_points: int = 0,
        point: float = 0.00001,
        method_override: str | None = None,
        k_override: int | None = None,
        lam_override: float | None = None,
    ) -> OrderIntent | None:
        if len(bars) < 30:
            return None

        prices = bars["close"].tolist()
        current = prices[-1]
        forecast_val, model_tag = self.forecast(
            prices, symbol, round_num, method_override, k_override, lam_override
        )
        if forecast_val is None:
            return None

        side = "buy" if forecast_val > current else "sell"
        atr_val = float(bars["atr"].iloc[-1]) if "atr" in bars.columns and pd.notna(bars["atr"].iloc[-1]) else current * 0.001

        return build_order_intent(
            symbol=symbol,
            side=side,
            size=size,
            entry=current,
            atr_value=atr_val,
            regime=regime,
            model_used=f"stable_{model_tag}",
            round_num=round_num,
            settings=self.settings,
            stop_level_points=stop_level_points,
            point=point,
        )
