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


# ---------- PRE-LIVE: validation gate briefing (before trading starts) ----------
class StrategyBucketResult(BaseModel):
    """One of the two algorithmic strategies run through the same validation gate."""

    bucket_id: Literal["ema", "visibility_geometric"]
    display_name: str
    passed_gate: bool
    selected_for_live: bool = False
    # Core gate KPIs (profitability-focused, not forecast MAE)
    insample_pf: float = 0.0
    insample_p: float = 1.0
    wf_pf: float = 0.0
    wf_p: float = 1.0
    cpcv_prob_positive: float = 0.0
    cpcv_pbo: float = 1.0
    dsr: float = 0.0
    fdr_pass: bool = False
    reject_reasons: list[str] = Field(default_factory=list)
    params: dict = Field(default_factory=dict)  # e.g. {"lambda": 0.08} or {"graph_window": 48}


class SymbolValidationSummary(BaseModel):
    symbol: str
    num_bars: int
    data_split: str = "3yr in-sample / 1yr blind OOS"
    buckets: list[StrategyBucketResult] = Field(default_factory=list)
    live_strategy: Literal["ema", "visibility_geometric", "stand_aside"] = "stand_aside"
    live_params: dict = Field(default_factory=dict)


class ValidationGateKPIs(BaseModel):
    """Typed quantitative output of run_validation — input to the pre-live briefing."""

    generated_at: datetime
    profile: str = "finals_24h"
    data_years: str = "4yr M15 history"
    symbols_tested: int
    symbols_cleared: int
    gate_criteria: dict[str, float | str] = Field(default_factory=dict)
    fdr_summary: dict = Field(default_factory=dict)
    per_symbol: list[SymbolValidationSummary] = Field(default_factory=list)
    validated_manifest: dict = Field(default_factory=dict)


class SailingChapter(BaseModel):
    """One chapter of the sailing-ship narrative for senior leadership."""

    title: str               # e.g. "Charting the Course (In-Sample Optimise)"
    sea_conditions: str      # market/data metaphor
    what_the_crew_did: str   # what the gate stage actually did
    instrument_reading: str  # KPI interpretation in plain language
    verdict: str             # pass / fail / caution for this stage


class PreLiveValidationReport(BaseModel):
    """Pre-live JSON deliverable — Nemotron narrates; numbers come from ValidationGateKPIs."""

    executive_summary: str
    sailing_metaphor_intro: str
    chapters: list[SailingChapter] = Field(default_factory=list)
    strategy_selection: list[dict] = Field(default_factory=list)  # per-symbol live choice
    symbols_to_trade: list[str] = Field(default_factory=list)
    symbols_to_avoid: list[str] = Field(default_factory=list)
    risk_posture: RiskPosture
    confidence: float = Field(ge=0, le=1)
    model_used: str = "local_fallback"
    generated_at: datetime


# ---------- DAILY: one-day round summary (Ctrl+C / round-end PDF via Pydantic AI) ----------
class SymbolHistoricalStats(BaseModel):
    symbol: str
    n_trades: int
    wins: int
    losses: int
    net_pnl: float
    win_rate: float


class HistoricalTradeStats(BaseModel):
    """Aggregate over every file in data/trade_logs/."""

    total_trades: int
    total_net_pnl: float
    win_rate: float
    log_files_read: int
    per_symbol: list[SymbolHistoricalStats] = Field(default_factory=list)


class DailyReportKPIs(BaseModel):
    """Typed quantitative input for the daily Pydantic AI agent."""

    report_date: str
    next_calendar_date: str
    round: int
    trader_persona_name: str
    historical: HistoricalTradeStats
    today_trades: list[dict] = Field(default_factory=list)
    last_round_summary: dict = Field(default_factory=dict)
    last_round_report: dict = Field(default_factory=dict)
    pre_live_briefing: dict = Field(default_factory=dict)
    macro_event_note: str = ""
    validated_manifest: dict = Field(default_factory=dict)
    edge_stats: dict = Field(default_factory=dict)
    validation_report_summary: dict = Field(default_factory=dict)
    northflank_logs: dict[str, str] = Field(default_factory=dict)


class DailyRoundReport(BaseModel):
    """One-day executive briefing — Pydantic AI agent narrates; numbers from DailyReportKPIs."""

    report_date: str  # e.g. "2026-06-26"
    executive_summary: str
    validation_strategy: str
    historical_trade_roundup: str
    log_insights: str
    validated_bucket_performance: str
    trader_name: str
    trader_reflections: list[str] = Field(default_factory=list)
    next_day_actions: list[str] = Field(default_factory=list)
    crypto_events_watchlist: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1, default=0.6)
    model_used: str = "local_fallback"
    generated_at: datetime
