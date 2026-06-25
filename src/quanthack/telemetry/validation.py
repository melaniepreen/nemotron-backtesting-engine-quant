"""Emit typed validation gate results to Logfire (Pydantic-instrumented)."""

from __future__ import annotations

from typing import Any

try:
    import logfire
except ImportError:
    logfire = None  # type: ignore[assignment]


def emit_validation_summary(report: dict[str, Any], validated: dict[str, Any]) -> None:
    """Parse gate KPIs through Pydantic and export a structured Logfire signal.

    Called when run_validation.py prints the summary table so the dashboard
    receives the same numbers leadership sees in the terminal.
    """
    if logfire is None:
        return

    try:
        from quanthack.feedback.validation_report import build_validation_gate_kpis

        kpis = build_validation_gate_kpis(report)
    except Exception as exc:
        logfire.warn("validation_telemetry_parse_failed", error=str(exc))
        return

    with logfire.span(
        "validation_results_summary",
        symbols_tested=kpis.symbols_tested,
        symbols_cleared=kpis.symbols_cleared,
        profile=kpis.profile,
    ):
        logfire.info(
            "validation_gate_results",
            validated_symbols=sorted(validated.keys()),
            validated_count=len(validated),
            symbols_tested=kpis.symbols_tested,
            symbols_cleared=kpis.symbols_cleared,
            kpis=kpis.model_dump(mode="json"),
        )
