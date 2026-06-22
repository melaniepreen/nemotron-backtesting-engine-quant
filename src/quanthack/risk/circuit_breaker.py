"""Circuit breaker — halts active agents on drawdown threshold."""

from __future__ import annotations

import logging

from quanthack.agents.fallback import FallbackAgent
from quanthack.config import Settings

logger = logging.getLogger(__name__)


class CircuitBreaker:
    def __init__(self, settings: Settings):
        cb = settings.defaults.get("circuit_breaker", {})
        self.starting_equity = float(cb.get("starting_equity", settings.starting_equity))
        self.max_drawdown_usd = float(cb.get("max_drawdown_usd", settings.max_drawdown_usd))
        self.min_equity = self.starting_equity - self.max_drawdown_usd
        self.triggered = False
        self.fallback = FallbackAgent(
            symbol=settings.fallback_symbol,
            k=20,
            lot=float(cb.get("fallback_lot", 0.01)),
        )

    def check(self, current_equity: float) -> bool:
        if current_equity < self.min_equity:
            if not self.triggered:
                self.triggered = True
                logger.warning(
                    "circuit_breaker_triggered equity=%.2f threshold=%.2f",
                    current_equity,
                    self.min_equity,
                )
                try:
                    import logfire

                    logfire.warn(
                        "circuit_breaker_triggered",
                        equity=current_equity,
                        threshold=self.min_equity,
                    )
                except Exception:
                    pass
            return True
        return self.triggered

    def is_active(self) -> bool:
        return self.triggered

    def get_fallback_agent(self) -> FallbackAgent:
        return self.fallback
