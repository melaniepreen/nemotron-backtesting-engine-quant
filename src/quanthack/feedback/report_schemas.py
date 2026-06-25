"""Typed Pydantic schemas for the offline post-round strategy report.

These run ONLY offline at round end (never in the trading loop). The INPUT block
is the typed quantitative KPIs we hand to the model; the OUTPUT block is the
validated qualitative deliverable (guaranteed JSON, keyed to the four scored
metrics). Keeping these as plain Pydantic `BaseModel`s means they work whether
the report is generated via Pydantic AI + Nemotron or the deterministic local
fallback.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


# ---------- INPUT: typed quantitative KPIs ----------
class ScoredMetrics(BaseModel):
    cumulative_return_pct: float          # (E_final - 1_000_000)/1_000_000
    max_drawdown_pct: float               # peak-to-trough
    sharpe_15m: float                     # mean/std of 15-min equity returns, NON-annualised
    risk_discipline_flags: list[str] = Field(default_factory=list)


class OperationalKPIs(BaseModel):
    n_trades: int
    fill_rate: float
    avg_slippage_bps: float
    rejected_orders: int
    avg_effective_leverage: float
    peak_effective_leverage: float
    min_margin_level_pct: float           # closeness to the 30% stop-out
    stop_out_events: int
    time_in_market_pct: float
    turnover_notional: float


class SymbolKPI(BaseModel):
    symbol: str
    net_pnl: float
    n_trades: int
    win_rate: float
    equity_vol_contribution: float        # share of 15-min equity vol (Sharpe denominator)


class RoundKPIs(BaseModel):
    """The 'pydantic quantitative data' handed to the report model."""

    phase: Literal["elimination", "finals"]
    hours_remaining: float
    scored: ScoredMetrics
    operational: OperationalKPIs
    per_symbol: list[SymbolKPI] = Field(default_factory=list)
    scoring_weights: dict[str, float] = Field(
        default_factory=lambda: {"return": 0.70, "drawdown": 0.15, "sharpe": 0.10, "discipline": 0.05}
    )
    constraints: dict[str, float] = Field(
        default_factory=lambda: {"max_leverage": 30.0, "stop_out_margin_pct": 30.0, "initial_equity": 1_000_000.0}
    )


# ---------- OUTPUT: validated qualitative report ----------
class MetricDiagnosis(BaseModel):
    metric: Literal["return", "drawdown", "sharpe", "risk_discipline"]
    assessment: str
    primary_driver: str
    lever: str


class Finding(BaseModel):
    area: str
    severity: Literal["low", "medium", "high", "critical"]
    evidence: str                          # cite the KPI
    explanation: str


class Action(BaseModel):
    action: str
    rationale: str
    targets_metric: Literal["return", "drawdown", "sharpe", "risk_discipline", "multiple"]
    expected_effect: str
    risk: str
    priority: int = Field(ge=1)


class SymbolRecommendation(BaseModel):
    symbol: str
    decision: Literal["keep", "resize_up", "resize_down", "cut"]
    reason: str


class RiskPosture(BaseModel):
    target_effective_leverage: float
    per_trade_risk_fraction: float
    crypto_allocation_fraction: float
    per_round_drawdown_cap_pct: float
    notes: str


class StrategyReport(BaseModel):
    """The JSON deliverable."""

    summary: str
    what_went_wrong: list[Finding] = Field(default_factory=list)
    kpi_diagnosis: list[MetricDiagnosis] = Field(default_factory=list)
    next_actions: list[Action] = Field(default_factory=list)
    instrument_recommendations: list[SymbolRecommendation] = Field(default_factory=list)
    recommended_risk_posture: RiskPosture
    confidence: float = Field(ge=0, le=1)
    generated_at: datetime
