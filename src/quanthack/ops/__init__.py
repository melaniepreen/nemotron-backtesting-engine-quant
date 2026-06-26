"""Interactive ops console — Nemotron-guided validation, live, and reports."""

from quanthack.ops.tasks import (
    close_positions,
    load_validated_summary,
    run_all_validation_shards,
    run_daily_report,
    run_live_trading,
)

__all__ = [
    "close_positions",
    "load_validated_summary",
    "run_all_validation_shards",
    "run_daily_report",
    "run_live_trading",
]
