"""Offline post-round strategy report — typed, validated, sponsor-stack JSON.

Runs ONLY at round end (Ctrl+C / 22:00 rollover), never in the trading loop. It
translates the typed quantitative KPIs (`RoundKPIs`) into a validated qualitative
diagnosis (`StrategyReport`) keyed to the four scored metrics.

Model routing (all OFFLINE):
  * Preferred: Pydantic AI `Agent` with `output_type=StrategyReport`, routed to
    Nemotron via the Pydantic AI Gateway (where Doubleword access lives) and
    traced in Logfire. Configure with REPORT_MODEL, e.g.
    "gateway/doubleword:nemotron-3-ultra", or a direct NVIDIA OpenAI-compatible
    endpoint via NVIDIA_BASE_URL + NVIDIA_API_KEY.
  * Fallback: if `pydantic_ai` is not installed or no model/key is configured, a
    deterministic local builder produces the SAME typed `StrategyReport` from the
    KPIs — so the pipeline never hard-depends on an external LLM to trade.

No Nemotron key is required for live trading; it only enriches this offline report.
"""

from __future__ import annotations

import json
import os
import pathlib
from datetime import datetime, timezone

from quanthack.feedback.report_schemas import (
    Action,
    Finding,
    MetricDiagnosis,
    RiskPosture,
    RoundKPIs,
    StrategyReport,
    SymbolRecommendation,
)

try:
    import logfire
except ImportError:
    logfire = None  # type: ignore[assignment]

try:
    from pydantic_ai import Agent
except ImportError:
    Agent = None  # type: ignore[assignment]


# Nemotron via the Pydantic AI Gateway (Doubleword access lives here).
MODEL = os.environ.get("REPORT_MODEL", "gateway/doubleword:nemotron-3-ultra")

_INSTRUCTIONS = (
    "You are a quant post-round analyst for the Quanthack FINALS. "
    "Final Score = 70% Return Rank + 15% Drawdown Rank + 10% non-annualised 15-min "
    "equity Sharpe Rank + 5% Risk Discipline. Return is CUMULATIVE vs $1,000,000 and "
    "COMPOUNDS; max leverage 30x; force-liquidation at 30% margin; the board is BLINDED; "
    "a blow-up is unrecoverable. Diagnose what hurt EACH scored metric using the KPIs, "
    "then give concrete, rule-COMPLIANT next actions. Prioritise protecting the compounding "
    "base and smooth 15-min equity (Sharpe+DD = 25%) while taking only bounded return-rank "
    "risk. Never propose violating competition rules. Be specific and cite the KPI evidence."
)


def _llm_available() -> bool:
    """True only if Pydantic AI is installed AND a model/credential is configured."""
    if Agent is None:
        return False
    if MODEL.startswith("gateway/"):
        return bool(os.environ.get("PYDANTIC_AI_GATEWAY_API_KEY") or os.environ.get("LOGFIRE_TOKEN"))
    return bool(os.environ.get("NVIDIA_API_KEY"))


def _build_agent():
    if MODEL.startswith("gateway/"):
        return Agent(MODEL, output_type=StrategyReport, instructions=_INSTRUCTIONS)
    # Direct OpenAI-compatible NVIDIA endpoint.
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    model = OpenAIChatModel(
        os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3-ultra"),
        provider=OpenAIProvider(
            base_url=os.environ["NVIDIA_BASE_URL"],
            api_key=os.environ["NVIDIA_API_KEY"],
        ),
    )
    return Agent(model, output_type=StrategyReport, instructions=_INSTRUCTIONS)


def _fallback_report(kpis: RoundKPIs) -> StrategyReport:
    """Deterministic, rule-based report when no LLM is configured. Produces the
    same typed `StrategyReport` so downstream consumers are model-agnostic."""
    s = kpis.scored
    op = kpis.operational

    findings: list[Finding] = []
    if s.max_drawdown_pct >= 0.07:
        findings.append(Finding(
            area="drawdown", severity="high",
            evidence=f"max_drawdown_pct={s.max_drawdown_pct:.2%}",
            explanation="Drawdown breached the 7% finals cap — erodes the compounding base and DD rank.",
        ))
    if op.min_margin_level_pct < 250:
        findings.append(Finding(
            area="risk_discipline", severity="critical" if op.min_margin_level_pct < 100 else "high",
            evidence=f"min_margin_level_pct={op.min_margin_level_pct:.0f}%",
            explanation="Margin level approached the 30% force-liquidation; a stop-out is unrecoverable.",
        ))
    if op.peak_effective_leverage > 5.0:
        findings.append(Finding(
            area="risk_discipline", severity="high",
            evidence=f"peak_effective_leverage={op.peak_effective_leverage:.1f}x",
            explanation="Peak leverage exceeded the 5x hard cap; trim exposure to protect Sharpe+DD.",
        ))
    if s.sharpe_15m < 0:
        findings.append(Finding(
            area="sharpe", severity="medium",
            evidence=f"sharpe_15m={s.sharpe_15m:.3f}",
            explanation="Negative 15-min equity Sharpe — the equity curve was choppy and net-negative.",
        ))

    diagnosis = [
        MetricDiagnosis(metric="return", assessment=f"cumulative {s.cumulative_return_pct:.2%}",
                        primary_driver="net edge after costs across validated symbols",
                        lever="bounded per-trade risk; only trade FDR/CPCV survivors"),
        MetricDiagnosis(metric="drawdown", assessment=f"max DD {s.max_drawdown_pct:.2%}",
                        primary_driver="position concentration + equity-vol spikes",
                        lever="tighten per_round_drawdown_cap_pct; diversify into low-vol pairs"),
        MetricDiagnosis(metric="sharpe", assessment=f"15m Sharpe {s.sharpe_15m:.3f}",
                        primary_driver="volatility of the 15-min equity curve",
                        lever="vol-target the 15-min equity returns toward target_std"),
        MetricDiagnosis(metric="risk_discipline", assessment=f"flags={len(s.risk_discipline_flags)}",
                        primary_driver="margin proximity / leverage / order conduct",
                        lever="keep effective leverage ~3x; de-risk at 250% margin level"),
    ]

    actions = [
        Action(action="Hold effective leverage near 3x (hard cap 5x)",
               rationale="Cumulative compounding makes a stop-out unrecoverable.",
               targets_metric="multiple", expected_effect="lower DD, smoother Sharpe, clean discipline",
               risk="slightly lower upside variance", priority=1),
        Action(action="Keep the 15-min equity vol-targeter engaged",
               rationale="Sharpe denominator is the std of 15-min equity returns.",
               targets_metric="sharpe", expected_effect="higher non-annualised Sharpe + shallower DD",
               risk="dampened gains in strong trends", priority=2),
        Action(action="Cap crypto risk share <= 15%",
               rationale="Crypto 15-min vol disproportionately hurts Sharpe+DD.",
               targets_metric="drawdown", expected_effect="smoother equity", risk="less crypto upside", priority=3),
    ]

    recs = [
        SymbolRecommendation(
            symbol=k.symbol,
            decision="cut" if k.net_pnl < 0 and k.n_trades >= 3 else ("resize_down" if k.net_pnl < 0 else "keep"),
            reason=f"net_pnl={k.net_pnl:.0f}, win_rate={k.win_rate:.2f}, vol_share={k.equity_vol_contribution:.2f}",
        )
        for k in kpis.per_symbol
    ]

    posture = RiskPosture(
        target_effective_leverage=3.0,
        per_trade_risk_fraction=0.012,
        crypto_allocation_fraction=0.15,
        per_round_drawdown_cap_pct=0.07,
        notes="Protective finals defaults: protect the compounding base; engineer smooth 15-min equity.",
    )

    summary = (
        f"[{kpis.phase}] return {s.cumulative_return_pct:.2%}, max DD {s.max_drawdown_pct:.2%}, "
        f"15m Sharpe {s.sharpe_15m:.3f} over {op.n_trades} trades. "
        + ("Clean conduct." if not s.risk_discipline_flags else f"Flags: {', '.join(s.risk_discipline_flags)}.")
    )

    return StrategyReport(
        summary=summary,
        what_went_wrong=findings,
        kpi_diagnosis=diagnosis,
        next_actions=actions,
        instrument_recommendations=recs,
        recommended_risk_posture=posture,
        confidence=0.55,
        generated_at=datetime.now(timezone.utc),
    )


def generate_report(kpis: RoundKPIs) -> StrategyReport:
    """Generate the typed report. Uses Nemotron via Pydantic AI when configured,
    else the deterministic local fallback. Traced in Logfire when available."""
    def _run() -> StrategyReport:
        if _llm_available():
            try:
                agent = _build_agent()
                result = agent.run_sync(kpis.model_dump_json())
                return getattr(result, "output", None) or result.data  # type: ignore[attr-defined]
            except Exception:
                if logfire is not None:
                    logfire.warn("strategy_report LLM failed — using local fallback")
        return _fallback_report(kpis)

    if logfire is not None:
        with logfire.span("strategy_report", phase=kpis.phase, hours_left=kpis.hours_remaining):
            return _run()
    return _run()


def write_report(kpis: RoundKPIs, path: str = "config/params.json") -> dict:
    """Generate and persist the report into params.json['last_round_report']."""
    report = generate_report(kpis)
    payload = json.loads(report.model_dump_json())
    p = pathlib.Path(path)
    data = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    data["last_round_report"] = payload
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")
    if logfire is not None:
        logfire.info("strategy report written", confidence=report.confidence)
    return payload
