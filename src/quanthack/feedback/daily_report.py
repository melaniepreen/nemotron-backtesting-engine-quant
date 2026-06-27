"""One-day round summary — Pydantic AI agent + Logfire, PDF on Desktop at Ctrl+C.

Gathers ALL historical trade logs, validation gate context, and round-end KPIs,
then runs a typed Pydantic AI Agent (Nemotron via Doubleword/Gateway by default)
inside a Logfire span. A mock trader persona reflects on cumulative performance
and suggests process improvements. Falls back deterministically when no LLM key
is configured. Requires fpdf2 for PDF; writes Markdown otherwise.
"""

from __future__ import annotations

import json
import logging
import os
import textwrap
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from quanthack.config import Settings, configure_logfire
from quanthack.feedback.llm_routing import build_report_agent, llm_available, llm_route_label, report_model
from quanthack.feedback.report_pdf import (
    format_claude_summary,
    format_northflank_logs,
    format_strategy_report,
)
from quanthack.feedback.report_schemas import (
    DailyReportKPIs,
    DailyRoundReport,
    HistoricalTradeStats,
    SymbolHistoricalStats,
)

logger = logging.getLogger(__name__)

try:
    import logfire
except ImportError:
    logfire = None  # type: ignore[assignment]

DEFAULT_TRADER_NAME = "Morgan Chen"


def _trader_persona_name() -> str:
    return os.environ.get("DAILY_REPORT_TRADER_NAME", DEFAULT_TRADER_NAME).strip() or DEFAULT_TRADER_NAME


def _ascii_safe(text: str) -> str:
    """fpdf2 core fonts only support latin-1; normalize common unicode punctuation."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2264": "<=",
        "\u2265": ">=",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _desktop_dir() -> Path:
    home = Path.home()
    for name in ("Desktop", "OneDrive/Desktop", "OneDrive/桌面"):
        candidate = home / name
        if candidate.is_dir():
            return candidate
    return home


def _latest_file(directory: Path, pattern: str) -> Path | None:
    if not directory.is_dir():
        return None
    files = sorted(directory.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def _trade_dedupe_key(trade: dict) -> tuple:
    return (
        trade.get("symbol"),
        trade.get("timestamp") or trade.get("ts") or trade.get("time"),
        trade.get("side"),
        trade.get("size") or trade.get("volume"),
        trade.get("retcode"),
    )


def load_historical_trades(settings: Settings) -> tuple[list[dict], int]:
    """Load and dedupe every trade across data/trade_logs/*.json."""
    log_dir = settings.root_dir / "data" / "trade_logs"
    if not log_dir.is_dir():
        return [], 0

    seen: set[tuple] = set()
    merged: list[dict] = []
    files_read = 0

    for path in sorted(log_dir.glob("trades_*.json"), key=lambda p: p.stat().st_mtime):
        try:
            batch = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Skipping trade log %s: %s", path.name, exc)
            continue
        if not isinstance(batch, list):
            continue
        files_read += 1
        for trade in batch:
            if not isinstance(trade, dict):
                continue
            key = _trade_dedupe_key(trade)
            if key in seen:
                continue
            seen.add(key)
            merged.append({**trade, "_source_log": path.name})

    return merged, files_read


def summarize_historical_trades(trades: list[dict], log_files_read: int) -> HistoricalTradeStats:
    per_sym: dict[str, dict[str, float | int]] = {}
    total_net = 0.0
    wins = losses = 0

    for t in trades:
        sym = t.get("symbol")
        if not sym:
            continue
        bucket = per_sym.setdefault(sym, {"n": 0, "wins": 0, "losses": 0, "net": 0.0})
        bucket["n"] = int(bucket["n"]) + 1
        profit = t.get("profit")
        if profit is not None:
            p = float(profit)
            total_net += p
            bucket["net"] = float(bucket["net"]) + p
            if p > 0:
                wins += 1
                bucket["wins"] = int(bucket["wins"]) + 1
            elif p < 0:
                losses += 1
                bucket["losses"] = int(bucket["losses"]) + 1

    decided = wins + losses
    per_symbol = [
        SymbolHistoricalStats(
            symbol=sym,
            n_trades=int(d["n"]),
            wins=int(d["wins"]),
            losses=int(d["losses"]),
            net_pnl=round(float(d["net"]), 2),
            win_rate=round(int(d["wins"]) / int(d["n"]), 4) if d["n"] else 0.0,
        )
        for sym, d in sorted(per_sym.items())
    ]

    return HistoricalTradeStats(
        total_trades=len(trades),
        total_net_pnl=round(total_net, 2),
        win_rate=round(wins / decided, 4) if decided else 0.0,
        log_files_read=log_files_read,
        per_symbol=per_symbol,
    )


def _validated_manifest(params: dict[str, Any]) -> dict[str, Any]:
    validated = params.get("validated") or {}
    if validated:
        return validated
    stable = params.get("stable_expert") or {}
    return {
        sym: {
            "method": entry.get("round1_method", "ema"),
            "lambda": entry.get("lambda"),
            "k": entry.get("k"),
            "source": "stable_expert",
        }
        for sym, entry in stable.items()
        if isinstance(entry, dict)
    }


def build_daily_report_kpis(
    settings: Settings,
    trades: list[dict] | None = None,
    trade_log_path: Path | None = None,
    params_path: Path | None = None,
) -> DailyReportKPIs:
    """Build typed KPIs from params, validation artifacts, and all historical logs."""
    params_path = params_path or (settings.root_dir / "config" / "params.json")
    params: dict[str, Any] = {}
    if params_path.exists():
        params = json.loads(params_path.read_text(encoding="utf-8"))

    historical_trades, files_read = load_historical_trades(settings)
    if trades is None and trade_log_path and trade_log_path.exists():
        trades = json.loads(trade_log_path.read_text(encoding="utf-8"))
    today_trades = trades or []

    # Ensure today's session trades are included even if not yet flushed to disk.
    if today_trades:
        seen = {_trade_dedupe_key(t) for t in historical_trades}
        for t in today_trades:
            if _trade_dedupe_key(t) not in seen:
                historical_trades.append(t)

    backtests = settings.root_dir / "data" / "backtests"
    validation_path = _latest_file(backtests, "validation_*.json")
    validation_report: dict[str, Any] | None = None
    if validation_path:
        validation_report = json.loads(validation_path.read_text(encoding="utf-8"))

    northflank_logs: dict[str, str] = {}
    try:
        from quanthack.ops.northflank_cli import collect_validation_logs

        northflank_logs = collect_validation_logs(lines_per_job=20)
    except Exception as exc:
        logger.debug("Northflank logs unavailable for daily report: %s", exc)

    report_date = date.today()
    return DailyReportKPIs(
        report_date=report_date.isoformat(),
        next_calendar_date=(report_date + timedelta(days=1)).isoformat(),
        round=settings.competition_round,
        trader_persona_name=_trader_persona_name(),
        historical=summarize_historical_trades(historical_trades, files_read),
        today_trades=today_trades[:200],
        last_round_summary=params.get("last_round_summary", {}),
        last_round_report=params.get("last_round_report", {}),
        pre_live_briefing=params.get("pre_live_briefing", {}),
        macro_event_note=params.get("macro_event_note", ""),
        validated_manifest=_validated_manifest(params),
        edge_stats=params.get("edge_stats", {}),
        validation_report_summary={
            "path": str(validation_path) if validation_path else None,
            "generated": (validation_report or {}).get("generated"),
            "validated": (validation_report or {}).get("validated", {}),
            "symbols_tested": len((validation_report or {}).get("symbols", {})),
            "symbols_cleared": len((validation_report or {}).get("validated", {})),
        },
        northflank_logs=northflank_logs,
    )


_DAILY_INSTRUCTIONS = (
    "You are the desk lead for a quant FX/crypto finals competition AND you channel a mock trader "
    "persona (trader_persona_name in the KPIs). Write a ONE-DAY end-of-day DailyRoundReport.\n\n"
    "RULES:\n"
    "  • Numbers come ONLY from the DailyReportKPIs JSON — never invent trades or P&L.\n"
    "  • historical_trade_roundup MUST synthesize ALL historical trades (historical block), "
    "not just today_trades. Cite total_trades, total_net_pnl, win_rate, and per-symbol leaders/laggards.\n"
    "  • trader_name MUST equal trader_persona_name from the KPIs.\n"
    "  • trader_reflections: 3-5 first-person coaching notes FROM the mock trader's perspective — "
    "honest self-critique on discipline, sizing, symbol selection, and what to do differently tomorrow "
    "to improve competition score (return rank + drawdown + 15m Sharpe + risk discipline).\n"
    "  • validation_strategy: explain MCPT/CPCV/FDR gate and which buckets cleared.\n"
    "  • log_insights: what today's logs + last_round_summary risk_flags imply.\n"
    "  • northflank_logs in KPIs (when present): cite validation job tail lines in log_insights.\n"
    "  • validated_bucket_performance: EMA vs Visibility-Geometric survivors vs live/historical edge.\n"
    "  • next_day_actions: 3-6 concrete, rule-compliant actions.\n"
    "  • crypto_events_watchlist: 3-6 macro/crypto events for next_calendar_date.\n"
    "  • Set confidence 0-1 based on data quality (sparse history → lower confidence).\n"
    "  • Never propose violating competition rules (30x leverage, 30% stop-out)."
)


def _build_agent():
    return build_report_agent(DailyRoundReport, _DAILY_INSTRUCTIONS)


def _fallback_daily_report(kpis: DailyReportKPIs) -> DailyRoundReport:
    summary = kpis.last_round_summary or {}
    strategy = kpis.last_round_report or {}
    hist = kpis.historical
    val = kpis.validation_report_summary or {}

    net_today = summary.get("net_profit", 0)
    n_today = summary.get("orders_submitted", len(kpis.today_trades))
    cleared = val.get("symbols_cleared", len(kpis.validated_manifest))

    exec_summary = (
        f"Round {kpis.round} closed with today's net P&L ${float(net_today):,.2f} across "
        f"{n_today} order(s). All-time: {hist.total_trades} trades, "
        f"net ${hist.total_net_pnl:,.2f}, win rate {hist.win_rate:.1%}. "
        f"Validation gate cleared {cleared} symbol(s)."
    )

    validation_strategy = (
        "Offline MCPT validation (in-sample permute, walk-forward MCPT, CPCV P(positive), "
        "PBO, DSR, Benjamini-Hochberg FDR). Live orders use only FDR/CPCV survivors; "
        "EMA vs Visibility-Geometric horse-race picks the bucket per symbol."
    )
    if kpis.pre_live_briefing.get("executive_summary"):
        validation_strategy += " " + kpis.pre_live_briefing["executive_summary"][:400]

    sym_lines = [
        f"{s.symbol}: {s.n_trades} trades, net ${s.net_pnl:,.2f}, WR {s.win_rate:.1%}"
        for s in hist.per_symbol
    ]
    historical_roundup = (
        f"Read {hist.log_files_read} log file(s). Cumulative {hist.total_trades} trades, "
        f"net ${hist.total_net_pnl:,.2f}, win rate {hist.win_rate:.1%}. "
        + ("Per symbol: " + "; ".join(sym_lines[:12]) if sym_lines else "No closed trades in history.")
    )

    observations = summary.get("key_observations") or []
    risk_flags = summary.get("risk_flags") or []
    log_insights = "; ".join(observations) if observations else "No round observations recorded."
    if risk_flags:
        log_insights += " Risk flags: " + "; ".join(risk_flags)
    if kpis.northflank_logs:
        nf_note = "; ".join(
            f"{job}: {lines.splitlines()[-1][:120]}"
            for job, lines in list(kpis.northflank_logs.items())[:4]
            if lines.strip()
        )
        if nf_note:
            log_insights += f" Northflank tails: {nf_note}"

    live_pnl = {s.symbol: s.net_pnl for s in hist.per_symbol}
    perf_lines = []
    for sym, entry in kpis.validated_manifest.items():
        method = entry.get("method", "ema")
        pnl = live_pnl.get(sym, 0.0)
        perf_lines.append(f"{sym} ({method}): historical net ${pnl:,.2f}")
    bucket_perf = (
        "Validated bucket vs historical P&L: " + ", ".join(perf_lines)
        if perf_lines
        else "No validated symbols in manifest — check run_validation.py output."
    )

    name = kpis.trader_persona_name
    reflections = [
        f"{name}: With {hist.total_trades} trades logged, I need to respect the validated gate — "
        "no impulse adds on symbols that failed CPCV.",
        f"{name}: Historical win rate "
        f"{hist.win_rate:.1%} — tomorrow I cut size on repeat losers and keep crypto <= 15% risk share.",
        f"{name}: Competition score weights smooth 15m equity; I'll avoid stacking correlated FX during "
        "macro windows.",
    ]
    if hist.total_net_pnl < 0:
        reflections.insert(
            0,
            f"{name}: Cumulative P&L is negative (${hist.total_net_pnl:,.2f}) — protect the compounding "
            "base before chasing return rank.",
        )

    next_actions = [
        a.get("action", "") for a in (strategy.get("next_actions") or []) if a.get("action")
    ]
    if not next_actions:
        next_actions = [
            "Re-run validation if market regime shifted materially.",
            "Keep crypto allocation <= 15% of risk budget.",
            "Review Logfire spans for fill errors and margin proximity.",
        ]

    crypto_watch = [
        "Monitor BTC/ETH overnight funding and weekend gap risk.",
        "Watch US macro calendar (CPI, NFP, FOMC) for USD-correlated crypto moves.",
        "Stand down crypto if rolling 15m vol exceeds storm_vol threshold.",
    ]
    if kpis.macro_event_note:
        crypto_watch.insert(0, kpis.macro_event_note)

    return DailyRoundReport(
        report_date=kpis.report_date,
        executive_summary=exec_summary,
        validation_strategy=validation_strategy,
        historical_trade_roundup=historical_roundup,
        log_insights=log_insights,
        validated_bucket_performance=bucket_perf,
        trader_name=name,
        trader_reflections=reflections,
        next_day_actions=next_actions,
        crypto_events_watchlist=crypto_watch,
        confidence=0.55 if hist.total_trades >= 5 else 0.4,
        model_used="local_fallback",
        generated_at=datetime.now(timezone.utc),
    )


def generate_daily_report(kpis: DailyReportKPIs) -> DailyRoundReport:
    """Run the Pydantic AI agent inside a Logfire span; fall back locally."""

    def _run() -> DailyRoundReport:
        if llm_available():
            try:
                agent = _build_agent()
                result = agent.run_sync(kpis.model_dump_json())
                out = getattr(result, "output", None) or result.data  # type: ignore[attr-defined]
                out.trader_name = out.trader_name or kpis.trader_persona_name
                out.model_used = report_model()
                return out
            except Exception as exc:
                if logfire is not None:
                    logfire.warn("daily_report_agent_failed", error=str(exc))
                logger.exception("Daily report agent failed: %s", exc)
        else:
            logger.warning("No report LLM configured — using local daily report fallback")
        return _fallback_daily_report(kpis)

    if logfire is not None:
        with logfire.span(
            "daily_report_agent",
            report_date=kpis.report_date,
            round=kpis.round,
            historical_trades=kpis.historical.total_trades,
            trader=kpis.trader_persona_name,
            model=report_model() if llm_available() else "local_fallback",
            route=llm_route_label() if llm_available() else "local_fallback",
        ):
            report = _run()
            logfire.info(
                "daily_report_generated",
                trader=report.trader_name,
                confidence=report.confidence,
                model=report.model_used,
            )
            return report
    return _run()


def _wrap_lines(text: str, width: int = 90) -> list[str]:
    lines: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        wrapped = textwrap.wrap(para, width=width)
        if wrapped:
            lines.extend(wrapped)
        else:
            for i in range(0, len(para), width):
                lines.append(para[i : i + width])
    return lines


def _pdf_lines(pdf: Any, lines: list[str], *, leading: float = 5) -> None:
    for line in lines:
        if not line:
            continue
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, leading, line)


def _write_pdf(report: DailyRoundReport, kpis: DailyReportKPIs, path: Path) -> Path:
    title = f"QuantHack Daily Report - {report.report_date}"

    try:
        from fpdf import FPDF
    except ImportError:
        md_path = path.with_suffix(".md")
        md_path.write_text(_report_markdown(report, title), encoding="utf-8")
        return md_path

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.set_margins(15, 15, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.set_x(pdf.l_margin)
    pdf.cell(0, 10, _ascii_safe(title), ln=True)
    pdf.ln(4)

    sections: list[tuple[str, str | list[str]]] = [
        ("Executive Summary", _ascii_safe(report.executive_summary)),
        ("Claude Round Summary", _ascii_safe(format_claude_summary(kpis.last_round_summary))),
        ("Nemotron Strategy Diagnosis", _ascii_safe(format_strategy_report(kpis.last_round_report))),
        ("Validation Strategy", _ascii_safe(report.validation_strategy)),
        ("Historical Trade Roundup", _ascii_safe(report.historical_trade_roundup)),
        ("What the Logs Were Telling Me", _ascii_safe(report.log_insights)),
        ("Northflank Validation Logs", _ascii_safe(format_northflank_logs(kpis.northflank_logs))),
        ("Validated Bucket Performance", _ascii_safe(report.validated_bucket_performance)),
        (f"Trader Reflections ({report.trader_name})", [_ascii_safe(r) for r in report.trader_reflections]),
        ("Next Day Actions", [_ascii_safe(a) for a in report.next_day_actions]),
        ("Crypto & Global Events to Watch", [_ascii_safe(e) for e in report.crypto_events_watchlist]),
    ]

    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 7, _ascii_safe(heading))
        pdf.set_font("Helvetica", "", 10)
        if isinstance(body, list):
            for item in body:
                _pdf_lines(pdf, _wrap_lines(f"- {item}"))
                pdf.ln(1)
        else:
            _pdf_lines(pdf, _wrap_lines(body))
        pdf.ln(4)

    pdf.output(str(path))
    return path


def _report_markdown(report: DailyRoundReport, title: str) -> str:
    lines = [
        f"# {title}",
        "",
        "## Executive Summary",
        report.executive_summary,
        "",
        "## Validation Strategy",
        report.validation_strategy,
        "",
        "## Historical Trade Roundup",
        report.historical_trade_roundup,
        "",
        "## What the Logs Were Telling Me",
        report.log_insights,
        "",
        "## Validated Bucket Performance",
        report.validated_bucket_performance,
        "",
        f"## Trader Reflections ({report.trader_name})",
    ]
    lines += [f"- {r}" for r in report.trader_reflections]
    lines += ["", "## Next Day Actions"]
    lines += [f"- {a}" for a in report.next_day_actions]
    lines += ["", "## Crypto & Global Events to Watch"]
    lines += [f"- {e}" for e in report.crypto_events_watchlist]
    return "\n".join(lines)


def write_daily_report(
    settings: Settings,
    trades: list[dict] | None = None,
    trade_log_path: Path | None = None,
    params_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate JSON + PDF/MD daily report on Desktop (or output_dir).

    Returns (json_path, pdf_or_md_path).
    """
    configure_logfire(settings)
    kpis = build_daily_report_kpis(settings, trades, trade_log_path, params_path)
    report = generate_daily_report(kpis)

    out_dir = output_dir or _desktop_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"daily_report_{report.report_date}_{ts}.json"
    pdf_path = out_dir / f"daily_report_{report.report_date}_{ts}.pdf"

    payload = json.loads(report.model_dump_json())
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    final_path = _write_pdf(report, kpis, pdf_path)
    if not final_path.exists():
        md_alt = pdf_path.with_suffix(".md")
        final_path = md_alt if md_alt.exists() else pdf_path

    params_path = params_path or (settings.root_dir / "config" / "params.json")
    if params_path.exists():
        data = json.loads(params_path.read_text(encoding="utf-8"))
        data["last_daily_report"] = payload
        params_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    logger.info("Daily report saved: %s (model=%s, trader=%s)", final_path, report.model_used, report.trader_name)
    return json_path, final_path
