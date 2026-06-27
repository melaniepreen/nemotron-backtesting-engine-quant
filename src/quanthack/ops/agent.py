"""Nemotron 3 Ultra ops copilot — conversational helper for the popup console."""

from __future__ import annotations

import json
import logging
from typing import Any

from quanthack.config import Settings, configure_logfire
from quanthack.feedback.llm_routing import build_chat_agent, llm_available, llm_route_label, report_model
from quanthack.ops.tasks import load_validated_summary

logger = logging.getLogger(__name__)

_INSTRUCTIONS = """\
You are the QuantHack ops copilot powered by Nemotron 3 Ultra.
You help the trader run validation, live trading, position closes, and daily reports.

Rules:
- Never place trades or change params yourself — only explain what the console will run.
- Validation uses MCPT + finals gate; only validated symbols are traded live.
- Local validation runs Python on this PC; Northflank validation runs `northflank start job run` for shard/merge jobs and downloads params.json.
- Live trading dispatches EMAExpert or VisibilityExpert per symbol from params.json.
- Nemotron is offline-only (reports); it does not pick trades.
- Be concise, actionable, and honest about risk (especially closing positions).
- When asked about validated symbols, use the CONTEXT JSON provided with each message.
"""


def _context_block() -> str:
    summary = load_validated_summary()
    return json.dumps(
        {
            "report_model": report_model(),
            "llm_route": llm_route_label(),
            "validated_count": summary["count"],
            "validated_symbols": summary["symbols"],
            "validated_detail": summary["detail_lines"],
        },
        indent=2,
    )


def _fallback_reply(user_message: str) -> str:
    summary = load_validated_summary()
    sym_text = ", ".join(summary["symbols"]) if summary["symbols"] else "(none — run validation)"
    return (
        f"[Local fallback — no LLM key or pydantic-ai missing]\n"
        f"Model configured: {report_model()} ({llm_route_label()})\n"
        f"Validated: {summary['count']} symbol(s): {sym_text}\n\n"
        f"You asked: {user_message}\n\n"
        "Use the RUN menu (Y/N prompts) to execute validation, live trading, "
        "close positions, or daily report."
    )


class OpsCopilot:
    """Thin wrapper around the Nemotron chat agent."""

    def __init__(self) -> None:
        settings = Settings.load()
        configure_logfire(settings)
        self._agent: Any | None = None
        if llm_available():
            try:
                self._agent = build_chat_agent(_INSTRUCTIONS)
            except Exception as exc:
                logger.warning("Ops copilot agent unavailable: %s", exc)

    @property
    def model_label(self) -> str:
        return llm_route_label()

    def greet(self) -> str:
        summary = load_validated_summary()
        sym_part = (
            f"{summary['count']} validated: {', '.join(summary['symbols'])}"
            if summary["symbols"]
            else "no validated symbols yet — start with validation"
        )
        if self._agent is None:
            return (
                f"QuantHack Ops Console (local mode)\n"
                f"Report model: {report_model()}\n"
                f"Status: {sym_part}\n\n"
                "Set NEMOTRON_API_KEY (https://build.nvidia.com), DOUBLEWORD_API_KEY, "
                "or PYDANTIC_AI_GATEWAY_API_KEY + pip install pydantic-ai for Nemotron chat."
            )
        return (
            f"QuantHack Ops Console — Nemotron 3 Ultra ({self.model_label})\n"
            f"Validated: {sym_part}\n\n"
            "Chat below, or answer the Y/N workflow prompts to run jobs."
        )

    def ask(self, user_message: str) -> str:
        if not user_message.strip():
            return "Ask me about validation, live trading, closing positions, or the daily report."
        if self._agent is None:
            return _fallback_reply(user_message)

        prompt = f"CONTEXT:\n{_context_block()}\n\nUSER:\n{user_message.strip()}"
        try:
            result = self._agent.run_sync(prompt)
            output = getattr(result, "output", None) or getattr(result, "data", None)
            if output is None:
                return str(result)
            return str(output)
        except Exception as exc:
            logger.exception("Ops copilot failed: %s", exc)
            return f"Nemotron error: {exc}\n\n{_fallback_reply(user_message)}"
