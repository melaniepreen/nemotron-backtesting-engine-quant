#!/usr/bin/env python3
"""Smoke test sponsor integrations — Pydantic, Logfire, Nemotron, Northflank.

Verifies typed schemas, observability export, a minimal LLM round-trip, and
(optional) Northflank API auth. Does not place trades or run full validation.

Usage (PowerShell):
    $env:PYTHONUTF8=1; python scripts/smoke_sponsors.py
    $env:PYTHONUTF8=1; python scripts/smoke_sponsors.py --skip-llm
    $env:PYTHONUTF8=1; python scripts/smoke_sponsors.py --section nemotron
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
import urllib.error
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Allow local runs without Logfire project setup noise.
os.environ.setdefault("LOGFIRE_IGNORE_NO_CONFIG", "1")

# Load .env before any sponsor credential checks (single-section runs too).
from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

PASS = "[PASS]"
FAIL = "[FAIL]"
WARN = "[WARN]"

results: list[tuple[str, str, str]] = []


def _bar(n: int = 60) -> str:
    return "-" * n


def run_section(name: str, fn, *, required: bool = True) -> bool:
    print(f"\n{_bar()}")
    print(f"  {name}")
    print(_bar())
    try:
        fn()
        results.append((name, "PASS", ""))
        print(f"\n{PASS}  PASS")
        return True
    except AssertionError as exc:
        status = "FAIL" if required else "WARN"
        results.append((name, status, str(exc)))
        print(f"\n{FAIL if required else WARN}  {status}: {exc}")
        return not required
    except Exception as exc:
        status = "FAIL" if required else "WARN"
        results.append((name, status, str(exc)))
        print(f"\n{FAIL if required else WARN}  {status}: {exc}")
        print(traceback.format_exc())
        return not required


def _load_settings():
    from quanthack.config import Settings

    return Settings.load()


def _northflank_token() -> str | None:
    for key in ("NORTHFLANK_API_TOKEN", "NF_API_TOKEN", "NORTHFLANK_TOKEN"):
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


# ---------------------------------------------------------------------------
# 1 — Pydantic typed schemas (live + report I/O)
# ---------------------------------------------------------------------------


def test_pydantic_schemas():
    from datetime import datetime, timezone

    from quanthack.feedback.report_schemas import (
        DailyReportKPIs,
        DailyRoundReport,
        HistoricalTradeStats,
        PreLiveValidationReport,
        RiskPosture,
        ValidationGateKPIs,
    )
    from quanthack.schemas import OrderIntent, SizingDecision

    order = OrderIntent(
        symbol="EURUSD",
        side="buy",
        size=0.01,
        stop_loss=1.0950,
        take_profit=1.1100,
        regime="stable",
        model_used="smoke",
        round=1,
        entry_price=1.1000,
    )
    assert order.symbol == "EURUSD"

    sizing = SizingDecision(action="trade", size=0.01, reason="ok", diagnostics={})
    assert sizing.action == "trade"

    kpis = ValidationGateKPIs(
        generated_at=datetime.now(timezone.utc),
        symbols_tested=1,
        symbols_cleared=0,
        per_symbol=[],
    )
    assert kpis.symbols_tested == 1

    report = PreLiveValidationReport(
        executive_summary="Smoke test summary.",
        sailing_metaphor_intro="Harbour checks complete.",
        chapters=[],
        symbols_to_trade=[],
        symbols_to_avoid=["EURUSD"],
        risk_posture=RiskPosture(
            target_effective_leverage=5.0,
            per_trade_risk_fraction=0.005,
            crypto_allocation_fraction=0.15,
            per_round_drawdown_cap_pct=0.07,
            notes="smoke",
        ),
        confidence=0.5,
        model_used="local",
        generated_at=datetime.now(timezone.utc),
    )
    assert report.confidence == 0.5

    daily_kpis = DailyReportKPIs(
        report_date="2026-06-26",
        next_calendar_date="2026-06-27",
        round=1,
        trader_persona_name="Morgan Chen",
        historical=HistoricalTradeStats(
            total_trades=3, total_net_pnl=50.0, win_rate=0.67, log_files_read=1,
        ),
    )
    daily = DailyRoundReport(
        report_date="2026-06-26",
        executive_summary="Smoke daily.",
        validation_strategy="MCPT gate.",
        historical_trade_roundup="3 trades, net $50.",
        log_insights="Clean logs.",
        validated_bucket_performance="EMA cleared.",
        trader_name="Morgan Chen",
        trader_reflections=["Stay disciplined."],
        next_day_actions=["Hold leverage ~3x."],
        crypto_events_watchlist=["Watch BTC funding."],
        confidence=0.5,
        generated_at=datetime.now(timezone.utc),
    )
    assert daily_kpis.trader_persona_name == daily.trader_name
    print("  OrderIntent, SizingDecision, ValidationGateKPIs, PreLiveValidationReport, DailyReportKPIs OK")
    print(f"  Sample KPI JSON keys: {list(kpis.model_dump().keys())[:5]}...")


# ---------------------------------------------------------------------------
# 2 — Logfire / Pydantic observability
# ---------------------------------------------------------------------------


def test_logfire():
    try:
        import logfire
    except ImportError as exc:
        raise AssertionError("logfire package not installed — pip install logfire") from exc

    settings = _load_settings()
    from quanthack.config import configure_logfire

    configure_logfire(settings)

    token_set = bool(settings.logfire_token)
    print(f"  LOGFIRE_TOKEN: {'set' if token_set else 'NOT SET'}")

    with logfire.span("sponsor_smoke_test", component="logfire"):
        logfire.info(
            "sponsor_smoke_ping",
            pydantic_instrumented=True,
            token_configured=token_set,
        )

    if not token_set:
        print(f"  {WARN} Logfire configured locally only (send_to_logfire=False path not used when token missing after configure)")
        print(f"  {WARN} Set LOGFIRE_TOKEN to export spans to the Pydantic Logfire dashboard")


# ---------------------------------------------------------------------------
# 3 — Validation → Pydantic KPIs → Logfire (same path as run_validation.py)
# ---------------------------------------------------------------------------


def test_validation_telemetry():
    from quanthack.feedback.validation_report import build_validation_gate_kpis
    from quanthack.telemetry.validation import emit_validation_summary

    sample_report = {
        "symbols": {
            "EURGBP": {
                "ema": {
                    "passed": True,
                    "insample_lambda": 0.02,
                    "insample_pf": 1.02,
                    "insample_p": 0.01,
                    "walk_forward": {"profit_factor": 1.01},
                    "wf_p": 0.02,
                    "finals_gate": {"passed": True},
                    "cpcv": {"prob_positive": 0.65, "pbo": 0.15},
                    "dsr": {"dsr": 0.4},
                }
            }
        },
        "validated": {
            "EURGBP": {
                "method": "ema",
                "lambda": 0.02,
                "insample_pf": 1.02,
                "insample_p": 0.01,
                "wf_pf": 1.01,
                "wf_p": 0.02,
            }
        },
        "fdr": {"ema": {"EURGBP": True}},
        "config": {"finals_gate": True, "alpha": 0.05},
    }

    kpis = build_validation_gate_kpis(sample_report)
    assert kpis.symbols_cleared >= 1
    assert kpis.per_symbol, "expected at least one SymbolValidationSummary"

    emit_validation_summary(sample_report, sample_report["validated"])
    print(f"  ValidationGateKPIs built: tested={kpis.symbols_tested} cleared={kpis.symbols_cleared}")
    print(f"  Logfire span validation_results_summary emitted (check Logfire dashboard)")


# ---------------------------------------------------------------------------
# 4 — Nemotron via Pydantic AI Gateway (Doubleword) or direct NVIDIA
# ---------------------------------------------------------------------------


def test_nemotron():
    from pydantic import BaseModel

    from quanthack.feedback.llm_routing import build_report_agent, llm_available, llm_route_label

    if not llm_available():
        raise AssertionError(
            "No report LLM configured. Set DOUBLEWORD_API_KEY, NEMOTRON_API_KEY, "
            "or PYDANTIC_AI_GATEWAY_API_KEY / LOGFIRE_TOKEN (pylf_...) with "
            "REPORT_MODEL=doubleword:nvidia/nemotron-3-ultra-550b-a55b."
        )

    try:
        import logfire
    except ImportError:
        logfire = None  # type: ignore[assignment]

    class SmokeReply(BaseModel):
        message: str
        sponsor: str = "quanthack"

    agent = build_report_agent(
        SmokeReply,
        "Reply with JSON only. Set message to exactly 'sponsor-smoke-ok' and sponsor to 'nemotron'.",
    )
    route = llm_route_label()
    prompt = (
        "Reply with JSON only. Set message to exactly 'sponsor-smoke-ok' and sponsor to 'nemotron'."
    )

    def _call():
        result = agent.run_sync(prompt)
        out = getattr(result, "output", None) or result.data  # type: ignore[attr-defined]
        assert out.message.strip().lower() == "sponsor-smoke-ok", f"unexpected message: {out.message!r}"
        return out

    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout

    timeout_s = int(os.environ.get("SPONSOR_SMOKE_LLM_TIMEOUT", "120"))

    def _run_with_timeout():
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_call)
            try:
                return future.result(timeout=timeout_s)
            except FuturesTimeout as exc:
                raise AssertionError(f"Nemotron call timed out after {timeout_s}s") from exc

    if logfire is not None:
        with logfire.span("sponsor_smoke_nemotron", route=route):
            reply = _run_with_timeout()
    else:
        reply = _run_with_timeout()

    print(f"  Route: {route}")
    print(f"  Reply: message={reply.message!r} sponsor={reply.sponsor!r}")


# ---------------------------------------------------------------------------
# 5 — Northflank API (optional — local dev may skip)
# ---------------------------------------------------------------------------


def test_northflank():
    from quanthack.ops.northflank_cli import (
        fetch_job_logs,
        job_id,
        northflank_available,
        project_id,
    )

    token = _northflank_token()
    platform_env = any(
        os.environ.get(k)
        for k in (
            "NF_PLATFORM",
            "NF_PROJECT_ID",
            "NF_SERVICE_ID",
        )
    )
    has_job_config = bool(os.environ.get("NORTHFLANK_PROJECT_ID"))

    if platform_env:
        print(f"  {PASS} Running on Northflank platform (NF_* runtime env detected)")
        return

    connected = False
    if northflank_available():
        sample = fetch_job_logs(job_id("merge"), lines=3, timeout_seconds=15.0)
        if sample:
            print(f"  Northflank CLI OK — sample logs from {job_id('merge')} in {project_id()}")
            print(f"    …{sample.splitlines()[-1][:80]}")
            connected = True
        else:
            print("  Northflank CLI found but no logs returned — run: northflank login")

    if not connected and token:
        url = os.environ.get("NF_API_HOST", "https://api.northflank.com").rstrip("/") + "/v1/projects?limit=1"
        req = urllib.request.Request(
            url,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                status = resp.status
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:200]
            raise AssertionError(f"Northflank API HTTP {exc.code}: {detail}") from exc

        assert status == 200, f"unexpected HTTP {status}"
        payload = json.loads(body)
        projects = payload.get("data", payload).get("projects", payload.get("projects", []))
        n = len(projects) if isinstance(projects, list) else "?"
        print(f"  Northflank API auth OK — projects visible: {n}")
        connected = True

    if connected:
        return

    if has_job_config:
        raise AssertionError(
            "Northflank job names are configured but not connected. "
            "Run `northflank login` (CLI) or set NORTHFLANK_API_TOKEN for API log fetch."
        )

    raise AssertionError(
        "Set NORTHFLANK_PROJECT_ID + run `northflank login`, or set NORTHFLANK_API_TOKEN."
    )


SECTIONS = {
    "pydantic": ("1. Pydantic schemas", test_pydantic_schemas, True),
    "logfire": ("2. Logfire observability", test_logfire, True),
    "validation": ("3. Validation → Logfire telemetry", test_validation_telemetry, True),
    "nemotron": ("4. Nemotron LLM round-trip", test_nemotron, False),
    "northflank": ("5. Northflank connectivity", test_northflank, False),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test sponsor integrations")
    parser.add_argument("--section", choices=list(SECTIONS.keys()), help="Run one section only")
    parser.add_argument("--skip-llm", action="store_true", help="Skip Nemotron API call")
    parser.add_argument("--skip-northflank", action="store_true", help="Skip Northflank check")
    args = parser.parse_args()

    to_run = list(SECTIONS.items())
    if args.section:
        to_run = [(args.section, SECTIONS[args.section])]
    if args.skip_llm:
        to_run = [(k, v) for k, v in to_run if k != "nemotron"]
    if args.skip_northflank:
        to_run = [(k, v) for k, v in to_run if k != "northflank"]

    for _, (label, fn, required) in to_run:
        run_section(label, fn, required=required)

    print(f"\n{'=' * 60}")
    print("  SUMMARY")
    print("=" * 60)
    passed = sum(1 for _, st, _ in results if st == "PASS")
    warned = sum(1 for _, st, _ in results if st == "WARN")
    failed = sum(1 for _, st, _ in results if st == "FAIL")
    for name, status, detail in results:
        icon = PASS if status == "PASS" else (WARN if status == "WARN" else FAIL)
        print(f"  {icon}  {name} ({status})")
        if detail and status != "PASS":
            print(f"       {detail[:160]}")

    print(f"\n  {passed} passed, {warned} warned, {failed} failed")
    if failed:
        sys.exit(1)
    if warned:
        print(f"\n  {WARN} Optional sponsor checks skipped or not configured — core stack OK")
    else:
        print(f"\n  {PASS} All sponsor integrations verified")


if __name__ == "__main__":
    main()
