"""Volatile expert — TG(TCN/Transformer) with visibility graph (Stage 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quanthack.config import Settings
from quanthack.risk.stops import build_order_intent
from quanthack.schemas import OrderIntent

try:
    from ts2vg import NaturalVG
except ImportError:
    NaturalVG = None  # type: ignore[misc, assignment]


class VolatileExpert:
    """
    TG-style volatile expert.
    Uses visibility graph features + momentum signal until full GNN is trained.
    """

    def __init__(self, settings: Settings, backbone: str = "tcn", graph_window: int = 30):
        self.settings = settings
        self.backbone = backbone
        self.default_graph_window = graph_window

    def window_for(self, symbol: str) -> int:
        """Per-symbol GNN window from params.json, retuned by round-end feedback."""
        gnn = self.settings.params.get("gnn_window", {})
        return int(gnn.get(symbol, self.default_graph_window))

    def _graph_density(self, closes: np.ndarray) -> float:
        if NaturalVG is None or len(closes) < 5:
            return 0.0
        vg = NaturalVG()
        vg.build(closes.tolist())
        adj = vg.adjacency_matrix()
        n = len(closes)
        if n <= 1:
            return 0.0
        return float(adj.sum() / (n * (n - 1)))

    def _momentum_signal(self, bars: pd.DataFrame, window_size: int) -> float:
        closes = bars["close"].values
        if len(closes) < window_size:
            return 0.0
        window = closes[-window_size:]
        density = self._graph_density(window)
        ret = (window[-1] - window[0]) / window[0]
        # Combine graph connectivity with short momentum
        if self.backbone == "transformer":
            return ret * (1.0 + density)
        return ret * (0.5 + density)

    def decide(
        self,
        symbol: str,
        bars: pd.DataFrame,
        round_num: int,
        size: float,
        regime: str = "volatile",
        stop_level_points: int = 0,
        point: float = 0.00001,
        window_override: int | None = None,
    ) -> OrderIntent | None:
        window_size = int(window_override) if window_override else self.window_for(symbol)
        if len(bars) < window_size + 5:
            return None

        signal = self._momentum_signal(bars, window_size)
        if abs(signal) < 1e-6:
            return None

        current = float(bars["close"].iloc[-1])
        side = "buy" if signal > 0 else "sell"
        atr_val = float(bars["atr"].iloc[-1]) if "atr" in bars.columns and pd.notna(bars["atr"].iloc[-1]) else current * 0.002

        # Conservative sizing for volatile regime
        conservative_size = min(size, self.settings.default_lot)

        return build_order_intent(
            symbol=symbol,
            side=side,
            size=conservative_size,
            entry=current,
            atr_value=atr_val,
            regime=regime,
            model_used=f"TG({self.backbone.upper()})_m{window_size}",
            round_num=round_num,
            settings=self.settings,
            stop_level_points=stop_level_points,
            point=point,
        )
