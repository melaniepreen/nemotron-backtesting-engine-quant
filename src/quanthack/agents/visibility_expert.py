"""Visibility-Geometric live expert — VG-Regime Trader (Bucket B).

Uses the Lacasa (2008) horizontal visibility graph on a trailing window; regime
logic adapted from the geometry motivation in Gregnanin et al. (2026) Time-Geometric
model (arXiv:2605.21192). Validated offline via visibility_mcpt.py — same rule at
runtime, no GNN.
"""

from __future__ import annotations

import pandas as pd

from quanthack.backtest.visibility_graph import (
    DEFAULT_THRESHOLD,
    regime_label,
    signal_from_regime,
)
from quanthack.config import Settings
from quanthack.risk.stops import build_order_intent
from quanthack.schemas import OrderIntent


class VisibilityExpert:
    def __init__(self, settings: Settings):
        self.settings = settings
        cfg = settings.defaults.get("visibility_geometric", {})
        self.default_window = int(cfg.get("default_window", 48))
        self.default_threshold = float(cfg.get("default_threshold", DEFAULT_THRESHOLD))

    def params_for(self, symbol: str) -> tuple[int, float]:
        validated = self.settings.params.get("validated", {}).get(symbol, {})
        window = int(validated.get("window", self.default_window))
        threshold = float(validated.get("threshold", self.default_threshold))
        return window, threshold

    def decide(
        self,
        symbol: str,
        bars: pd.DataFrame,
        round_num: int,
        size: float,
        stop_level_points: int = 0,
        point: float = 0.00001,
        window_override: int | None = None,
        threshold_override: float | None = None,
    ) -> OrderIntent | None:
        window, threshold = self.params_for(symbol)
        if window_override is not None:
            window = window_override
        if threshold_override is not None:
            threshold = threshold_override

        if len(bars) < window + 2:
            return None

        prices = bars["close"].tolist()
        current = prices[-1]
        w = prices[-window:]
        regime = regime_label(w, threshold)
        sig = signal_from_regime(w, regime)
        if sig == 0.0:
            return None

        side = "buy" if sig > 0 else "sell"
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
            regime="volatile" if regime == "trend" else "stable",
            model_used=f"VG_w{window}_t{threshold:.2f}_{regime}",
            round_num=round_num,
            settings=self.settings,
            stop_level_points=stop_level_points,
            point=point,
        )
