"""Round-end feedback: Claude summary and Nemotron re-tuning (Stage 3)."""

from __future__ import annotations

import json
import logging
from typing import Any

from quanthack.config import Settings

logger = logging.getLogger(__name__)


ROUND_END_SCHEMA = {
    "type": "object",
    "properties": {
        "round": {"type": "integer"},
        "win_loss_by_regime": {"type": "object"},
        "realized_sharpe": {"type": "number"},
        "max_drawdown": {"type": "number"},
        "anomalies": {"type": "array", "items": {"type": "string"}},
        "recommendations": {"type": "object"},
    },
    "required": ["round", "win_loss_by_regime", "realized_sharpe", "max_drawdown", "anomalies"],
}


def summarize_round_with_claude(trades: list[dict], round_num: int, settings: Settings) -> dict[str, Any]:
    """Generate structured round-end summary via Claude API."""
    if not settings.anthropic_api_key:
        logger.warning("No ANTHROPIC_API_KEY — returning local summary")
        return _local_summary(trades, round_num)

    try:
        import anthropic

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        prompt = (
            "Summarize this trading round as JSON matching the schema. "
            f"Round: {round_num}. Trades: {json.dumps(trades[:200])}"
        )
        message = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        text = message.content[0].text
        start = text.find("{")
        end = text.rfind("}") + 1
        if start >= 0 and end > start:
            return json.loads(text[start:end])
    except Exception as exc:
        logger.exception("Claude summary failed: %s", exc)

    return _local_summary(trades, round_num)


def _local_summary(trades: list[dict], round_num: int) -> dict[str, Any]:
    wins = sum(1 for t in trades if t.get("success"))
    losses = len(trades) - wins
    return {
        "round": round_num,
        "win_loss_by_regime": {"stable": {"wins": wins, "losses": losses}},
        "realized_sharpe": 0.0,
        "max_drawdown": 0.0,
        "anomalies": [],
        "recommendations": {},
    }


def retune_from_summary(summary: dict[str, Any], current_params: dict[str, Any]) -> dict[str, Any]:
    """
    Apply Nemotron/Claude-driven re-tuning suggestions to params.
    Conservative defaults: nudge vol thresholds and EMA lambda slightly.
    """
    updated = json.loads(json.dumps(current_params))
    recs = summary.get("recommendations", {})

    for symbol, delta in recs.get("vol_threshold_delta", {}).items():
        if symbol in updated.get("vol_thresholds", {}):
            updated["vol_thresholds"][symbol] = max(
                0.0,
                updated["vol_thresholds"][symbol] + float(delta),
            )

    for symbol, lam in recs.get("ema_lambda", {}).items():
        if symbol in updated.get("stable_expert", {}):
            updated["stable_expert"][symbol]["lambda"] = float(lam)

    for symbol, m in recs.get("gnn_window", {}).items():
        updated.setdefault("gnn_window", {})[symbol] = max(10, min(60, int(m)))

    return updated


def run_round_end_feedback(
    trades: list[dict],
    round_num: int,
    settings: Settings,
    params_path: str | None = None,
) -> dict[str, Any]:
    summary = summarize_round_with_claude(trades, round_num, settings)
    path = params_path or str(settings.root_dir / "config" / "params.json")

    with open(path, encoding="utf-8") as f:
        current = json.load(f)

    updated = retune_from_summary(summary, current)
    updated["last_round_summary"] = summary

    with open(path, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2)

    try:
        import logfire

        logfire.info("round_end_feedback", round=round_num, summary=summary)
    except Exception:
        pass

    return updated
