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
    current["last_round_summary"] = summary
    with open(path, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2)

    try:
        import logfire

        logfire.info("round_end_feedback", round=round_num, summary=summary)
    except Exception:
        pass

    return current
