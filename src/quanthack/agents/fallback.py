"""Capital-preservation fallback agent — minimal dependencies."""

from __future__ import annotations

from quanthack.schemas import OrderIntent


class FallbackAgent:
    """Capital-preservation mode. No external API calls. No leverage beyond 1:5."""

    def __init__(self, symbol: str = "EURCHF", k: int = 20, lot: float = 0.01):
        self.symbol = symbol
        self.k = k
        self.lot = lot

    def decide(self, prices: list[float]) -> OrderIntent | None:
        if len(prices) < self.k:
            return None
        sma = sum(prices[-self.k :]) / self.k
        current = prices[-1]
        side = "buy" if current < sma else "sell"
        return OrderIntent(
            symbol=self.symbol,
            side=side,
            size=self.lot,
            stop_loss=current * (0.995 if side == "buy" else 1.005),
            regime="stable",
            model_used="fallback_sma20",
            round=0,
            entry_price=current,
        )
