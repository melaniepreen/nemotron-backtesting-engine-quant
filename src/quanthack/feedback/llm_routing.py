"""Report LLM routing — Doubleword, Pydantic AI Gateway, or direct NVIDIA."""

from __future__ import annotations

import os
from typing import Any, TypeVar

try:
    from pydantic_ai import Agent
except ImportError:
    Agent = None  # type: ignore[assignment,misc]

T = TypeVar("T")

DEFAULT_REPORT_MODEL = os.environ.get("REPORT_MODEL", "doubleword:nvidia/nemotron-3-ultra-550b-a55b")

_DOUBLEWORD_ALIASES = ("doubleword:", "gateway/doubleword:")


def report_model() -> str:
    return os.environ.get("REPORT_MODEL", DEFAULT_REPORT_MODEL)


def _doubleword_api_key() -> str | None:
    val = os.environ.get("DOUBLEWORD_API_KEY", "").strip()
    return val or None


def _nvidia_api_key() -> str | None:
    return os.environ.get("NEMOTRON_API_KEY") or os.environ.get("NVIDIA_API_KEY") or None


def llm_available() -> bool:
    """True when pydantic-ai is installed and any report LLM credential is set."""
    if Agent is None:
        return False
    model = report_model()
    if any(model.startswith(p) for p in _DOUBLEWORD_ALIASES):
        return _doubleword_api_key() is not None or _nvidia_api_key() is not None
    if model.startswith("gateway/"):
        return bool(
            os.environ.get("PYDANTIC_AI_GATEWAY_API_KEY")
            or os.environ.get("PAIG_API_KEY")
            or os.environ.get("LOGFIRE_TOKEN")
        )
    return _nvidia_api_key() is not None


def _build_nvidia_agent(output_type: type[T], instructions: str) -> Any:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    key = _nvidia_api_key()
    if not key:
        raise RuntimeError("Set NEMOTRON_API_KEY or NVIDIA_API_KEY for direct NVIDIA reports")
    base = os.environ.get("NEMOTRON_BASE_URL", os.environ.get("NVIDIA_BASE_URL", ""))
    name = os.environ.get("NEMOTRON_MODEL", os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"))
    llm = OpenAIChatModel(name, provider=OpenAIProvider(base_url=base, api_key=key))
    return Agent(llm, output_type=output_type, instructions=instructions)


def _doubleword_model_name(model: str) -> str:
    for prefix in _DOUBLEWORD_ALIASES:
        if model.startswith(prefix):
            return model[len(prefix):] or os.environ.get(
                "NEMOTRON_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"
            )
    return os.environ.get("NEMOTRON_MODEL", "nvidia/nemotron-3-ultra-550b-a55b")


def build_chat_agent(instructions: str) -> Any:
    """Build a plain-text Pydantic AI Agent for conversational ops help."""
    if Agent is None:
        raise RuntimeError("pydantic-ai is not installed")

    model = report_model()

    if any(model.startswith(p) for p in _DOUBLEWORD_ALIASES):
        api_key = _doubleword_api_key()
        if api_key:
            from pydantic_ai.models.openai import OpenAIChatModel
            from pydantic_ai.providers.openai import OpenAIProvider

            base = os.environ.get("DOUBLEWORD_BASE_URL", "https://api.doubleword.ai/v1")
            llm = OpenAIChatModel(
                _doubleword_model_name(model),
                provider=OpenAIProvider(base_url=base, api_key=api_key),
            )
            return Agent(llm, instructions=instructions)
        key = _nvidia_api_key()
        if not key:
            raise RuntimeError("Set DOUBLEWORD_API_KEY or NEMOTRON_API_KEY for chat")
        base = os.environ.get("NEMOTRON_BASE_URL", os.environ.get("NVIDIA_BASE_URL", ""))
        name = os.environ.get("NEMOTRON_MODEL", os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"))
        from pydantic_ai.models.openai import OpenAIChatModel
        from pydantic_ai.providers.openai import OpenAIProvider
        llm = OpenAIChatModel(name, provider=OpenAIProvider(base_url=base, api_key=key))
        return Agent(llm, instructions=instructions)

    if model.startswith("gateway/"):
        return Agent(model, instructions=instructions)

    key = _nvidia_api_key()
    if not key:
        raise RuntimeError("Set NEMOTRON_API_KEY for direct NVIDIA chat")
    base = os.environ.get("NEMOTRON_BASE_URL", os.environ.get("NVIDIA_BASE_URL", ""))
    name = os.environ.get("NEMOTRON_MODEL", os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"))
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider
    llm = OpenAIChatModel(name, provider=OpenAIProvider(base_url=base, api_key=key))
    return Agent(llm, instructions=instructions)


def build_report_agent(output_type: type[T], instructions: str) -> Any:
    """Build a Pydantic AI Agent for offline reports (pre-live or round-end)."""
    if Agent is None:
        raise RuntimeError("pydantic-ai is not installed")

    model = report_model()

    if any(model.startswith(p) for p in _DOUBLEWORD_ALIASES):
        api_key = _doubleword_api_key()
        if api_key:
            from pydantic_ai.models.openai import OpenAIChatModel
            from pydantic_ai.providers.openai import OpenAIProvider

            base = os.environ.get("DOUBLEWORD_BASE_URL", "https://api.doubleword.ai/v1")
            llm = OpenAIChatModel(
                _doubleword_model_name(model),
                provider=OpenAIProvider(base_url=base, api_key=api_key),
            )
            return Agent(llm, output_type=output_type, instructions=instructions)
        # Legacy configs may only have NVIDIA keys while REPORT_MODEL still says doubleword.
        return _build_nvidia_agent(output_type, instructions)

    if model.startswith("gateway/"):
        return Agent(model, output_type=output_type, instructions=instructions)

    return _build_nvidia_agent(output_type, instructions)


def llm_route_label() -> str:
    """Human-readable route for logs and smoke tests."""
    model = report_model()
    if any(model.startswith(p) for p in _DOUBLEWORD_ALIASES):
        if _doubleword_api_key():
            return f"doubleword ({_doubleword_model_name(model)})"
        return f"nvidia-direct fallback ({os.environ.get('NEMOTRON_MODEL', 'nemotron')})"
    if model.startswith("gateway/"):
        return f"gateway ({model})"
    return f"nvidia-direct ({os.environ.get('NEMOTRON_MODEL', 'nemotron')})"
