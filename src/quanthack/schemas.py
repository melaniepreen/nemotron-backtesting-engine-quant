"""Pydantic schemas for orders and regime decisions."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class RegimeFeatures(BaseModel):
    instrument: str
    rolling_vol: float
    trend_slope: float
    atr: float


class RegimeDecision(BaseModel):
    instrument: str
    regime: Literal["volatile", "stable"]
    confidence: float = Field(ge=0.0, le=1.0)


class OrderIntent(BaseModel):
    symbol: str
    side: Literal["buy", "sell"]
    size: float = Field(gt=0)
    stop_loss: float = Field(gt=0)
    take_profit: Optional[float] = None
    regime: Literal["volatile", "stable"]
    model_used: str
    round: int
    entry_price: Optional[float] = None

    @model_validator(mode="after")
    def validate_prices(self) -> OrderIntent:
        if self.entry_price is not None:
            if self.side == "buy" and self.stop_loss >= self.entry_price:
                raise ValueError("Buy stop_loss must be below entry price")
            if self.side == "sell" and self.stop_loss <= self.entry_price:
                raise ValueError("Sell stop_loss must be above entry price")
            if self.take_profit is not None:
                if self.side == "buy" and self.take_profit <= self.entry_price:
                    raise ValueError("Buy take_profit must be above entry price")
                if self.side == "sell" and self.take_profit >= self.entry_price:
                    raise ValueError("Sell take_profit must be below entry price")
        return self


class TradeResult(BaseModel):
    symbol: str
    success: bool
    retcode: int
    comment: str = ""
    order_intent: OrderIntent | None = None


class EdgeStats(BaseModel):
    """Realized per-(symbol, regime) edge used to estimate the Kelly fraction."""

    symbol: str
    regime: Literal["volatile", "stable"]
    win_prob: float = Field(ge=0.0, le=1.0)
    payoff_ratio: float = Field(gt=0.0)
    samples: int = Field(ge=0)


class SizingDecision(BaseModel):
    """Output of the sizing/risk node — either a survivable size or heave-to."""

    action: Literal["trade", "heave_to"]
    size: float = Field(ge=0.0)
    kelly_fraction: float
    risk_fraction: float
    reason: str = ""
    diagnostics: dict = Field(default_factory=dict)
