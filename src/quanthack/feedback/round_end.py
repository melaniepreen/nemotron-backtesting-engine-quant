"""Round-end feedback: a Claude summary of the round, traced to Logfire.

Kept deliberately small. There is no Nemotron re-tuning and no Kelly edge_stats
loop anymore — strategy parameters come solely from the offline MCPT validation
(scripts/run_validation.py). This module just produces a human-readable summary
of how the round went and records it.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pathlib

from quanthack.config import Settings

logger = logging.getLogger(__name__)


def _win_loss(trades: list[dict]) -> tuple[int, int, float]:
    """Count realised wins/losses and net profit from the trade log."""
    wins = losses = 0
    net = 0.0
    for t in trades:
        profit = t.get("profit")
        if profit is None:
            continue
        net += float(profit)
        if float(profit) > 0:
            wins += 1
        else:
            losses += 1
    return wins, losses, net


def _local_summary(trades: list[dict], round_num: int) -> dict[str, Any]:
    wins, losses, net = _win_loss(trades)
    accepted = sum(1 for t in trades if t.get("success"))
    return {
        "round": round_num,
        "orders_submitted": len(trades),
        "orders_accepted": accepted,
        "realised_wins": wins,
        "realised_losses": losses,
        "net_profit": round(net, 2),
        "anomalies": [],
    }


def summarize_round_with_claude(trades: list[dict], round_num: int, settings: Settings) -> dict[str, Any]:
    """Ask Claude for a short narrative summary; fall back to a local summary."""
    local = _local_summary(trades, round_num)
    if not settings.anthropic_api_key:
        logger.warning("No ANTHROPIC_API_KEY — using local summary only")
        return local

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        prompt = (
            "You are reviewing one round of an FX/crypto trading competition. "
            "Given these stats and trades, write a concise JSON object with keys: "
            "round, net_profit, win_rate, key_observations (array of short strings), "
            "risk_flags (array). Be honest and brief.\n"
            f"Stats: {json.dumps(local)}\n"
            f"Trades (truncated): {json.dumps(trades[:200], default=str)}"
        )
        message = client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        text = message.content[0].text
        start, end = text.find("{"), text.rfind("}") + 1
        if start >= 0 and end > start:
            parsed = json.loads(text[start:end])
            parsed.setdefault("round", round_num)
            return {**local, **parsed}
    except Exception as exc:
        logger.exception("Claude summary failed: %s", exc)

    return local


def _build_round_kpis(
    trades: list[dict],
    summary: dict[str, Any],
    settings: Settings,
    equity_returns_15m: list[float] | None,
    phase: str,
    hours_remaining: float,
):
    """Best-effort typed KPIs from the trade log + 15-min equity returns."""
    import statistics as st

    from quanthack.feedback.report_schemas import (
        OperationalKPIs,
        RoundKPIs,
        ScoredMetrics,
        SymbolKPI,
    )

    rets = equity_returns_15m or []
    sharpe_15m = 0.0
    if len(rets) >= 2:
        sd = st.pstdev(rets)
        sharpe_15m = (st.fmean(rets) / sd) if sd > 0 else 0.0
    cum_return = float(sum(rets))  # log/simple proxy of cumulative 15-min return

    per_symbol: dict[str, dict] = {}
    for t in trades:
        sym = t.get("symbol")
        if not sym:
            continue
        d = per_symbol.setdefault(sym, {"net": 0.0, "n": 0, "wins": 0})
        profit = t.get("profit")
        d["n"] += 1
        if profit is not None:
            d["net"] += float(profit)
            if float(profit) > 0:
                d["wins"] += 1

    sym_kpis = [
        SymbolKPI(
            symbol=sym, net_pnl=round(d["net"], 2), n_trades=d["n"],
            win_rate=round(d["wins"] / d["n"], 4) if d["n"] else 0.0,
            equity_vol_contribution=0.0,
        )
        for sym, d in per_symbol.items()
    ]

    accepted = int(summary.get("orders_accepted", 0))
    submitted = int(summary.get("orders_submitted", len(trades))) or 1
    return RoundKPIs(
        phase="finals" if phase == "finals" else "elimination",
        hours_remaining=float(hours_remaining),
        scored=ScoredMetrics(
            cumulative_return_pct=cum_return,
            max_drawdown_pct=abs(min(rets, default=0.0)),
            sharpe_15m=round(sharpe_15m, 4),
            risk_discipline_flags=list(summary.get("risk_flags", [])),
        ),
        operational=OperationalKPIs(
            n_trades=len(trades), fill_rate=round(accepted / submitted, 4),
            avg_slippage_bps=0.0, rejected_orders=submitted - accepted,
            avg_effective_leverage=0.0, peak_effective_leverage=0.0,
            min_margin_level_pct=float("inf"), stop_out_events=0,
            time_in_market_pct=0.0, turnover_notional=0.0,
        ),
        per_symbol=sym_kpis,
    )


def run_round_end_feedback(
    trades: list[dict],
    round_num: int,
    settings: Settings,
    params_path: str | None = None,
    equity_returns_15m: list[float] | None = None,
    phase: str = "finals",
    hours_remaining: float = 0.0,
) -> dict[str, Any]:
    summary = summarize_round_with_claude(trades, round_num, settings)
    path = params_path or str(settings.root_dir / "config" / "params.json")

    with open(path, encoding="utf-8") as f:
        current = json.load(f)
    current["last_round_summary"] = summary
    with open(path, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)

    try:
        import logfire

        logfire.info("round_end_feedback", round=round_num, summary=summary)
    except Exception:
        pass

    # Offline typed report (Nemotron via Pydantic AI, or local fallback). Never
    # required for trading — purely an auditable post-round diagnosis.
    strategy_payload: dict[str, Any] = {}
    try:
        from quanthack.feedback.strategy_report import write_report

        kpis = _build_round_kpis(trades, summary, settings, equity_returns_15m, phase, hours_remaining)
        strategy_payload = write_report(kpis, path=path)
    except Exception as exc:
        logger.warning("Strategy report skipped: %s", exc)

    northflank_logs: dict[str, str] = {}
    try:
        from quanthack.ops.northflank_cli import collect_validation_logs

        northflank_logs = collect_validation_logs(lines_per_job=25)
    except Exception as exc:
        logger.warning("Northflank log collection skipped: %s", exc)

    # Combined Claude + Nemotron + Northflank PDF on Desktop.
    try:
        from quanthack.feedback.report_pdf import write_round_end_desktop_pdf

        _, pdf_path = write_round_end_desktop_pdf(
            round_num=round_num,
            claude_summary=summary,
            strategy_report=strategy_payload,
            northflank_logs=northflank_logs,
        )
        logger.info("Round-end desktop PDF: %s", pdf_path)
    except Exception as exc:
        logger.warning("Round-end desktop PDF skipped: %s", exc)

    # One-day Nemotron daily PDF on Desktop (Ctrl+C / round rollover).
    try:
        from quanthack.feedback.daily_report import write_daily_report

        _, pdf_path = write_daily_report(settings, trades=trades, params_path=pathlib.Path(path))
        logger.info("Daily PDF report: %s", pdf_path)
    except Exception as exc:
        logger.warning("Daily PDF report skipped: %s", exc)

    with open(path, encoding="utf-8") as f:
        return json.load(f)
