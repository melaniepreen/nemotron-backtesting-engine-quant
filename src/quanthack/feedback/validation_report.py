"""Pre-live validation gate briefing — JSON (+ PDF) BEFORE trading starts.

This is NOT the round-end report. It runs once after `run_validation.py`
finishes, translating gate KPIs into a senior-leader narrative.

WHO DOES WHAT (read this once):
  • Algorithmic code picks params & live strategy  — grid-search, MCPT, CPCV,
    horse-race on net PF / P(positive) / PBO / DSR. No LLM in this chain.
  • Nemotron (offline, via Pydantic AI Gateway / Doubleword) EXPLAINS the gate
    results using a sailing-ship metaphor. It does not choose λ or flip trades.

Routing: REPORT_MODEL=gateway/doubleword:nemotron-3-ultra (Logfire-traced).
Fallback: deterministic local report with the same Pydantic schema.
"""

from __future__ import annotations

import json
import os
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from quanthack.feedback.report_schemas import (
    PreLiveValidationReport,
    RiskPosture,
    SailingChapter,
    StrategyBucketResult,
    SymbolValidationSummary,
    ValidationGateKPIs,
)

try:
    import logfire
except ImportError:
    logfire = None  # type: ignore[assignment]

try:
    from pydantic_ai import Agent
except ImportError:
    Agent = None  # type: ignore[assignment]

MODEL = os.environ.get("REPORT_MODEL", "gateway/doubleword:nemotron-3-ultra")

_SAILING_INSTRUCTIONS = (
    "You are the captain's log writer for a quant trading desk preparing to sail "
    "into a 24-hour finals competition. The SHIP is the trading system; the SEA is "
    "4 years of 15-minute market data; the CREW is the validation gate (not an LLM). "
    "You receive ONLY typed ValidationGateKPIs JSON — every number is already computed "
    "by backtests. Your job is to TRANSLATE, not to invent parameters or override "
    "algorithmic decisions.\n\n"
    "Use consistent sailing metaphors:\n"
    "  • In-sample optimise  = charting the course on familiar waters (3yr training)\n"
    "  • In-sample MCPT      = shaking the compass — if the route still 'works' on "
    "    scrambled seas, the edge was luck\n"
    "  • Walk-forward        = sailing unseen legs, re-charting each watch\n"
    "  • Walk-forward MCPT   = proving the unseen-leg success wasn't dumb luck\n"
    "  • CPCV / P(positive)  = many parallel voyages; what fraction reached profit?\n"
    "  • PBO                 = probability we picked a route that only looked good "
    "    in the harbour (overfit)\n"
    "  • DSR                 = deflated Sharpe — discounting for how many routes we tried\n"
    "  • FDR                 = correcting for testing 15 instruments at once\n"
    "  • Blind 1yr OOS       = the final open-ocean test before leaving port\n\n"
    "Two strategy buckets only: EMA (15m mean-reversion / multi-TF filter) and "
    "Visibility-Geometric (graph structure of price — periodic vs choppy seas, "
    "Gregnanin et al. 2026 / arXiv:2605.21192). Live strategy per symbol is ALREADY "
    "chosen by KPI horse-race between these two — reflect that in strategy_selection; "
    "do not change it.\n\n"
    "Audience: senior quant leader. Be precise, cite KPI numbers, be honest when "
    "symbols fail (stand aside is the correct decision). Never suggest violating "
    "competition rules (30x leverage cap, 30% stop-out)."
)


def _llm_available() -> bool:
    if Agent is None:
        return False
    if MODEL.startswith("gateway/"):
        return bool(os.environ.get("PYDANTIC_AI_GATEWAY_API_KEY") or os.environ.get("LOGFIRE_TOKEN"))
    return bool(os.environ.get("NVIDIA_API_KEY") or os.environ.get("NEMOTRON_API_KEY"))


def _build_agent():
    if MODEL.startswith("gateway/"):
        return Agent(MODEL, output_type=PreLiveValidationReport, instructions=_SAILING_INSTRUCTIONS)
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    base = os.environ.get("NEMOTRON_BASE_URL", os.environ.get("NVIDIA_BASE_URL", ""))
    key = os.environ.get("NEMOTRON_API_KEY", os.environ.get("NVIDIA_API_KEY", ""))
    name = os.environ.get("NEMOTRON_MODEL", "nvidia/nemotron-3-ultra")
    model = OpenAIChatModel(name, provider=OpenAIProvider(base_url=base, api_key=key))
    return Agent(model, output_type=PreLiveValidationReport, instructions=_SAILING_INSTRUCTIONS)


def build_validation_gate_kpis(validation_report: dict[str, Any]) -> ValidationGateKPIs:
    """Convert the raw JSON from run_validation into typed KPIs for the briefing."""
    symbols_data = validation_report.get("symbols", {})
    validated = validation_report.get("validated", {})
    fdr = validation_report.get("fdr", {})
    cfg = validation_report.get("config", {})

    per_symbol: list[SymbolValidationSummary] = []
    for sym, sym_result in symbols_data.items():
        if "error" in sym_result:
            continue
        ema = sym_result.get("ema", {})
        finals = ema.get("finals_gate", {})
        cpcv = ema.get("cpcv", {})
        dsr = ema.get("dsr", {})
        wf = ema.get("walk_forward", {})

        ema_bucket = StrategyBucketResult(
            bucket_id="ema",
            display_name="EMA mean-reversion (15m, multi-TF filter)",
            passed_gate=bool(finals.get("passed", ema.get("passed", False))),
            selected_for_live=sym in validated and validated[sym].get("method") == "ema",
            insample_pf=float(ema.get("insample_pf", 0)),
            insample_p=float(ema.get("insample_p", 1)),
            wf_pf=float(wf.get("profit_factor", 0)),
            wf_p=float(ema.get("wf_p", 1)),
            cpcv_prob_positive=float(cpcv.get("prob_positive", 0)),
            cpcv_pbo=float(cpcv.get("pbo", 1)),
            dsr=float(dsr.get("dsr", 0) if isinstance(dsr, dict) else 0),
            fdr_pass=bool(finals.get("fdr_pass", False)),
            reject_reasons=list(finals.get("reasons", [])),
            params={"lambda": validated.get(sym, {}).get("lambda")} if sym in validated else {},
        )

        vg = sym_result.get("visibility_geometric", {})
        vg_finals = vg.get("finals_gate", {})
        vg_cpcv = vg.get("cpcv", {})
        vg_dsr = vg.get("dsr", {})
        vg_wf = vg.get("walk_forward", {})

        vg_bucket = StrategyBucketResult(
            bucket_id="visibility_geometric",
            display_name="Visibility-Geometric regime (arXiv:2605.21192 — graph structure, no GNN in loop)",
            passed_gate=bool(vg_finals.get("passed", vg.get("passed", False))),
            selected_for_live=sym in validated and validated[sym].get("method") == "visibility_geometric",
            insample_pf=float(vg.get("insample_pf", 0)),
            insample_p=float(vg.get("insample_p", 1)),
            wf_pf=float(vg_wf.get("profit_factor", 0)),
            wf_p=float(vg.get("wf_p", 1)),
            cpcv_prob_positive=float(vg_cpcv.get("prob_positive", 0)),
            cpcv_pbo=float(vg_cpcv.get("pbo", 1)),
            dsr=float(vg_dsr.get("dsr", 0) if isinstance(vg_dsr, dict) else 0),
            fdr_pass=bool(vg_finals.get("fdr_pass", False)),
            reject_reasons=list(vg_finals.get("reasons", [])),
            params={
                "window": validated.get(sym, {}).get("window"),
                "threshold": validated.get(sym, {}).get("threshold"),
            } if sym in validated and validated[sym].get("method") == "visibility_geometric" else {},
        )

        live = "stand_aside"
        live_params: dict = {}
        if sym in validated:
            live = validated[sym].get("method", "ema")
            live_params = {k: v for k, v in validated[sym].items()
                           if k not in ("expert", "method", "gate")}

        per_symbol.append(SymbolValidationSummary(
            symbol=sym,
            num_bars=int(ema.get("num_bars", 0)),
            buckets=[ema_bucket, vg_bucket],
            live_strategy=live,  # type: ignore[arg-type]
            live_params=live_params,
        ))

    gate_cfg = {
        "net_pf_min": 1.0,
        "mcpt_alpha": float(cfg.get("alpha", 0.05)),
        "cpcv_prob_positive_min": 0.80,
        "pbo_max": 0.10,
        "dsr_min": 0.5,
        "finals_gate": bool(cfg.get("finals_gate", True)),
    }

    return ValidationGateKPIs(
        generated_at=datetime.now(timezone.utc),
        symbols_tested=len(symbols_data),
        symbols_cleared=len(validated),
        gate_criteria=gate_cfg,
        fdr_summary=fdr,
        per_symbol=per_symbol,
        validated_manifest=validated,
    )


def _fallback_pre_live_report(kpis: ValidationGateKPIs) -> PreLiveValidationReport:
    """Deterministic sailing narrative when Nemotron / Gateway is unavailable."""
    cleared = kpis.symbols_cleared
    tested = kpis.symbols_tested
    trade_syms = list(kpis.validated_manifest.keys())

    chapters = [
        SailingChapter(
            title="Leaving the Harbour (Data & Split)",
            sea_conditions=f"{kpis.data_years} of 15-minute candles — intraday seas, not daily horizons.",
            what_the_crew_did="Split the voyage log: first 3 years to learn the routes (in-sample), "
                              "final year as a blind open-ocean test (out-of-sample).",
            instrument_reading=f"Tested {tested} instruments across thousands of 12-hour session windows.",
            verdict="Charts prepared." if tested else "No charts — insufficient data.",
        ),
        SailingChapter(
            title="Shaking the Compass (In-Sample MCPT)",
            sea_conditions="Same wind statistics, but the wave sequence scrambled — destroys fake patterns.",
            what_the_crew_did="Grid-searched EMA λ on real 3yr data, then re-optimised on shuffled copies.",
            instrument_reading="Low p-value means the real edge beat ≥95% of random seas.",
            verdict="Crew rejects routes that only work on one lucky chart.",
        ),
        SailingChapter(
            title="Unseen Legs (Walk-Forward + WF MCPT)",
            sea_conditions="Rolling watches: re-chart on trailing window, sail the next leg blind.",
            what_the_crew_did="Measured out-of-sample net profit factor after costs; permuted unseen legs.",
            instrument_reading="WF PF > 1 required — the ship must make money on waters never used in tuning.",
            verdict=f"{cleared} symbol(s) still seaworthy after unseen-leg tests.",
        ),
        SailingChapter(
            title="Many Parallel Voyages (CPCV + PBO + DSR + FDR)",
            sea_conditions="Combinatorial cross-validation with purge/embargo — no peeking at future swells.",
            what_the_crew_did="Counted how often OOS voyages were profitable; measured overfit probability; "
                              "deflated Sharpe for multiple λ trials; Benjamini–Hochberg across 15 symbols.",
            instrument_reading="Need P(positive)≥0.80, PBO<0.10, DSR>0.5, and FDR-corrected MCPT significance.",
            verdict="Only symbols passing ALL guards receive sailing orders." if cleared else
                    "No symbol cleared — the honest order is to stay in port (stand aside).",
        ),
    ]

    selection = [
        {"symbol": s.symbol, "live_strategy": s.live_strategy, "params": s.live_params,
         "reason": "Highest net PF among buckets that passed the full gate"}
        for s in kpis.per_symbol if s.live_strategy != "stand_aside"
    ]

    avoid = [s.symbol for s in kpis.per_symbol if s.live_strategy == "stand_aside"]

    summary = (
        f"Pre-live briefing: {cleared}/{tested} symbols cleared the validation gate. "
        + (f"Approved to trade: {', '.join(trade_syms)}. " if trade_syms else "No live orders — stand aside. ")
        + "Strategy selection is algorithmic (backtest KPIs); this report narrates the voyage."
    )

    return PreLiveValidationReport(
        executive_summary=summary,
        sailing_metaphor_intro=(
            "The trading system is a sailing ship preparing for a 24-hour finals crossing. "
            "The validation gate is the crew's pre-departure inspection — it does not steer; "
            "it decides which routes (symbols × strategies) are seaworthy before we leave port."
        ),
        chapters=chapters,
        strategy_selection=selection,
        symbols_to_trade=trade_syms,
        symbols_to_avoid=avoid,
        risk_posture=RiskPosture(
            target_effective_leverage=3.0,
            per_trade_risk_fraction=0.012,
            crypto_allocation_fraction=0.15,
            per_round_drawdown_cap_pct=0.07,
            notes="Protect the compounding base; vol-target 15-min equity for Sharpe+DD.",
        ),
        confidence=0.6 if cleared else 0.85,
        model_used="local_fallback",
        generated_at=datetime.now(timezone.utc),
    )


def generate_pre_live_report(kpis: ValidationGateKPIs) -> PreLiveValidationReport:
    def _run() -> PreLiveValidationReport:
        if _llm_available():
            try:
                agent = _build_agent()
                result = agent.run_sync(kpis.model_dump_json())
                out = getattr(result, "output", None) or result.data  # type: ignore[attr-defined]
                out.model_used = MODEL
                return out
            except Exception as exc:
                if logfire is not None:
                    logfire.warn("pre_live_report LLM failed", error=str(exc))
        return _fallback_pre_live_report(kpis)

    if logfire is not None:
        with logfire.span(
            "pre_live_validation_report",
            symbols_tested=kpis.symbols_tested,
            symbols_cleared=kpis.symbols_cleared,
            model=MODEL,
        ):
            return _run()
    return _run()


def _write_pdf(report: PreLiveValidationReport, path: Path) -> None:
    """Write a simple text PDF briefing. Requires fpdf2; skips gracefully if missing."""
    try:
        from fpdf import FPDF
    except ImportError:
        # Markdown fallback — user can print to PDF from browser/editor.
        md_path = path.with_suffix(".md")
        lines = [
            "# Pre-Live Validation Briefing",
            "",
            report.executive_summary,
            "",
            report.sailing_metaphor_intro,
            "",
        ]
        for ch in report.chapters:
            lines += [f"## {ch.title}", f"**Sea:** {ch.sea_conditions}",
                      f"**Crew:** {ch.what_the_crew_did}",
                      f"**Instruments:** {ch.instrument_reading}",
                      f"**Verdict:** {ch.verdict}", ""]
        lines += ["## Live orders", f"Trade: {', '.join(report.symbols_to_trade) or 'NONE'}",
                  f"Avoid: {', '.join(report.symbols_to_avoid) or 'n/a'}"]
        md_path.write_text("\n".join(lines), encoding="utf-8")
        return

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "Pre-Live Validation Briefing", ln=True)
    pdf.set_font("Helvetica", "", 10)
    for para in textwrap.wrap(report.executive_summary, width=90):
        pdf.multi_cell(0, 5, para)
    pdf.ln(4)
    for ch in report.chapters:
        pdf.set_font("Helvetica", "B", 11)
        pdf.multi_cell(0, 6, ch.title)
        pdf.set_font("Helvetica", "", 9)
        for label, text in [("Sea", ch.sea_conditions), ("Crew", ch.what_the_crew_did),
                            ("Instruments", ch.instrument_reading), ("Verdict", ch.verdict)]:
            pdf.multi_cell(0, 5, f"{label}: {text}")
        pdf.ln(2)
    pdf.output(str(path))


def write_pre_live_briefing(
    validation_report: dict[str, Any],
    out_dir: Path,
    params_path: Path | None = None,
) -> tuple[Path, Path | None]:
    """Build KPIs, generate Nemotron/local report, write JSON + PDF/MD.

    Returns (json_path, pdf_or_md_path).
    """
    kpis = build_validation_gate_kpis(validation_report)
    report = generate_pre_live_report(kpis)

    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = out_dir / f"pre_live_briefing_{ts}.json"
    pdf_path = out_dir / f"pre_live_briefing_{ts}.pdf"

    payload = json.loads(report.model_dump_json())
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    _write_pdf(report, pdf_path)
    md_alt = pdf_path.with_suffix(".md")
    pdf_final = pdf_path if pdf_path.exists() else (md_alt if md_alt.exists() else None)

    if params_path and params_path.exists():
        data = json.loads(params_path.read_text(encoding="utf-8"))
        data["pre_live_briefing"] = payload
        params_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    if logfire is not None:
        logfire.info(
            "pre_live_briefing_written",
            json=str(json_path),
            pdf=str(pdf_final) if pdf_final else None,
            symbols_cleared=kpis.symbols_cleared,
            model=report.model_used,
        )

    return json_path, pdf_final
