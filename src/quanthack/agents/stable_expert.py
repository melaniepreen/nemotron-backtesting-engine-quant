"""EMA expert — the single, validated trading rule.

One-sided exponential moving average only (Hyndman: one-sided MAs are the only
ones valid for live forecasting). The lambda per symbol comes from the 4-stage
MCPT validation (scripts/run_validation.py -> config/params.json 'validated').
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quanthack.config import Settings
from quanthack.risk.stops import build_order_intent
from quanthack.schemas import OrderIntent


def ema_forecast(prices: list[float], lam: float) -> float | None:
    """One-sided EMA over the full price history (uses only past + current)."""
    if len(prices) < 2:
        return None
    ema_val = prices[0]
    for p in prices[1:]:
        ema_val = lam * p + (1 - lam) * ema_val
    return float(ema_val)


class EMAExpert:
    """Buy when the EMA sits above price, sell when below (mean reversion)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.default_lambda = float(settings.defaults.get("ema_lambda_default", 0.10))

    def lambda_for(self, symbol: str, lam_override: float | None = None) -> float:
        if lam_override is not None:
            return float(lam_override)
        validated = self.settings.params.get("validated", {}).get(symbol, {})
        if "lambda" in validated:
            return float(validated["lambda"])
        return self.default_lambda

    def decide(
        self,
        symbol: str,
        bars: pd.DataFrame,
        round_num: int,
        size: float,
        stop_level_points: int = 0,
        point: float = 0.00001,
        lam_override: float | None = None,
    ) -> OrderIntent | None:
        if len(bars) < 30:
            return None

        prices = bars["close"].tolist()
        current = prices[-1]
        lam = self.lambda_for(symbol, lam_override)
        forecast_val = ema_forecast(prices, lam)
        if forecast_val is None:
            return None

        side = "buy" if forecast_val > current else "sell"
        atr_val = (
            float(bars["atr"].iloc[-1])
            if "atr" in bars.columns and pd.notna(bars["atr"].iloc[-1])
            else current * 0.001
        )

        return build_order_intent(
            symbol=symbol,
            side=side,
            size=size,
            entry=current,
            atr_value=atr_val,
            regime="stable",
            model_used=f"EMA_lambda_{lam:.2f}",
            round_num=round_num,
            settings=self.settings,
            stop_level_points=stop_level_points,
            point=point,
        )


# Backwards-compatible alias.
StableExpert = EMAExpert
