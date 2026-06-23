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


def _trade_regime(trade: dict) -> str:
    oi = trade.get("order_intent") or {}
    return oi.get("regime", "stable")


def _trade_won(trade: dict) -> bool | None:
    """Return True/False from realized profit when present, else None.

    A trade dict is a TradeResult; realized P&L is only known if a `profit`
    field has been merged in from MT5 deal history (see MT5Client.closed_pnl).
    Without it we cannot know the *outcome*, only that the order was accepted.
    """
    if "profit" in trade and trade["profit"] is not None:
        return float(trade["profit"]) > 0
    return None


def compute_edge_stats(
    trades: list[dict], prior_p: float = 0.5, prior_strength: float = 20.0
) -> dict[str, Any]:
    """Per-(symbol, regime) realized win-rate with shrinkage toward a prior.

    Shrinkage (Chopra & Ziemba 1993: errors in the mean dominate Kelly risk)
    keeps low-sample win-rates from producing oversized Kelly bets next round.
    Only trades with realized profit information contribute to wins/losses.
    """
    stats: dict[str, Any] = {}
    for t in trades:
        outcome = _trade_won(t)
        if outcome is None:
            continue
        symbol = t.get("symbol", "UNKNOWN")
        regime = _trade_regime(t)
        node = stats.setdefault(symbol, {}).setdefault(regime, {"wins": 0, "losses": 0})
        if outcome:
            node["wins"] += 1
        else:
            node["losses"] += 1

    for symbol, regimes in stats.items():
        for regime, node in regimes.items():
            n = node["wins"] + node["losses"]
            node["samples"] = n
            node["win_prob_shrunk"] = round(
                (node["wins"] + prior_strength * prior_p) / (n + prior_strength), 4
            )
    return stats


def find_edge(edge_stats: dict[str, Any], payoff_ratio: float) -> list[dict[str, Any]]:
    """Rank (symbol, regime) by fractional Kelly edge — 'where am I winning?'."""
    ranked: list[dict[str, Any]] = []
    for symbol, regimes in edge_stats.items():
        for regime, node in regimes.items():
            p = float(node.get("win_prob_shrunk", 0.5))
            q = 1.0 - p
            full_kelly = p - q / max(payoff_ratio, 0.1)
            ranked.append(
                {
                    "symbol": symbol,
                    "regime": regime,
                    "win_prob": p,
                    "samples": node.get("samples", 0),
                    "kelly_edge": round(full_kelly, 4),
                }
            )
    ranked.sort(key=lambda r: r["kelly_edge"], reverse=True)
    return ranked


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

    # Realized edge per (symbol, regime) → feeds next round's Kelly sizing.
    sizing_cfg = settings.defaults.get("sizing", {})
    prior_p = float(sizing_cfg.get("prior_win_prob", 0.5))
    prior_strength = float(sizing_cfg.get("prior_strength", 20.0))
    edge_stats = compute_edge_stats(trades, prior_p=prior_p, prior_strength=prior_strength)
    if edge_stats:
        # Convert shrunk win-prob into wins/losses the sizing node consumes.
        updated["edge_stats"] = edge_stats
        edge_ranking = find_edge(edge_stats, payoff_ratio=settings.rr_ratio)
        summary["edge_ranking"] = edge_ranking
        summary["my_edge"] = edge_ranking[:3]
        logger.info("Round %d edge ranking: %s", round_num, edge_ranking[:3])
    else:
        logger.warning(
            "No realized P&L in trade log — edge_stats not updated. "
            "Merge MT5 closed-deal profit into the trade log to enable this."
        )

    with open(path, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2)

    try:
        import logfire

        logfire.info("round_end_feedback", round=round_num, summary=summary)
    except Exception:
        pass

    return updated
