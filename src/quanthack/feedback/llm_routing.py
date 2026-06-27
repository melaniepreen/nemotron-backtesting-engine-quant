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

_DOUBLEWORD_DIRECT_ALIASES = ("doubleword:",)
_DOUBLEWORD_LEGACY_ALIASES = ("gateway/doubleword:",)
_DOUBLEWORD_ALIASES = _DOUBLEWORD_DIRECT_ALIASES + _DOUBLEWORD_LEGACY_ALIASES

# Provider-specific model slugs (they differ between NVIDIA NIM and Doubleword).
NVIDIA_NEMOTRON_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DOUBLEWORD_NEMOTRON_MODEL = "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4"

_GATEWAY_REGIONS = {
    "eu": "https://gateway-eu.pydantic.dev/proxy/chat",
    "us": "https://gateway-us.pydantic.dev/proxy/chat",
}


def _env(name: str) -> str | None:
    val = os.environ.get(name, "").strip()
    return val or None


def report_model() -> str:
    return _env("REPORT_MODEL") or DEFAULT_REPORT_MODEL


def _doubleword_api_key() -> str | None:
    return _env("DOUBLEWORD_API_KEY")


def _nvidia_api_key() -> str | None:
    return _env("NEMOTRON_API_KEY") or _env("NVIDIA_API_KEY")


def _gateway_api_key() -> str | None:
    for name in ("PYDANTIC_AI_GATEWAY_API_KEY", "PAIG_API_KEY", "LOGFIRE_TOKEN"):
        val = _env(name)
        if val and val.startswith("pylf_"):
            return val
    return None


def _gateway_base_url() -> str:
    explicit = _env("LOGFIRE_GATEWAY_BASE_URL")
    if explicit:
        return explicit.rstrip("/")
    region = (_env("LOGFIRE_GATEWAY_REGION") or "").lower()
    if not region:
        key = _gateway_api_key() or ""
        if "_eu_" in key:
            region = "eu"
        elif "_us_" in key:
            region = "us"
        else:
            region = "eu"
    return _GATEWAY_REGIONS.get(region, _GATEWAY_REGIONS["eu"])


def _model_from_report_prefix(model: str) -> str | None:
    for prefix in _DOUBLEWORD_ALIASES:
        if model.startswith(prefix):
            suffix = model[len(prefix):].strip()
            return suffix or None
    if model.startswith("gateway/"):
        _, _, name = model.partition(":")
        return name.strip() or None
    return None


def _model_for_route(route: str) -> str:
    """Resolve the upstream model id for a chosen route."""
    override = _env("NEMOTRON_MODEL") or _env("NVIDIA_MODEL")
    if override:
        return override
    from_report = _model_from_report_prefix(report_model())
    if from_report:
        return from_report
    if route == "doubleword":
        return DOUBLEWORD_NEMOTRON_MODEL
    return NVIDIA_NEMOTRON_MODEL


def llm_available() -> bool:
    """True when pydantic-ai is installed and any report LLM credential is set."""
    if Agent is None:
        return False
    return bool(_doubleword_api_key() or _nvidia_api_key() or _gateway_api_key())


def _build_openai_agent(
    model_name: str,
    *,
    base_url: str,
    api_key: str,
    instructions: str,
    output_type: type[T] | None = None,
) -> Any:
    from pydantic_ai.models.openai import OpenAIChatModel
    from pydantic_ai.providers.openai import OpenAIProvider

    llm = OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(base_url=base_url, api_key=api_key),
    )
    if output_type is None:
        return Agent(llm, instructions=instructions)
    return Agent(llm, output_type=output_type, instructions=instructions)


def _build_nvidia_agent(
    instructions: str,
    output_type: type[T] | None = None,
) -> Any:
    key = _nvidia_api_key()
    if not key:
        raise RuntimeError("Set NEMOTRON_API_KEY or NVIDIA_API_KEY for direct NVIDIA Nemotron")
    base = _env("NEMOTRON_BASE_URL") or _env("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
    return _build_openai_agent(
        _model_for_route("nvidia"),
        base_url=base,
        api_key=key,
        instructions=instructions,
        output_type=output_type,
    )


def _build_logfire_gateway_agent(
    instructions: str,
    output_type: type[T] | None = None,
) -> Any:
    key = _gateway_api_key()
    if not key:
        raise RuntimeError(
            "Set PYDANTIC_AI_GATEWAY_API_KEY or LOGFIRE_TOKEN (pylf_...) for Logfire gateway"
        )
    return _build_openai_agent(
        _model_for_route("logfire-gateway"),
        base_url=_gateway_base_url(),
        api_key=key,
        instructions=instructions,
        output_type=output_type,
    )


def _build_doubleword_direct_agent(
    instructions: str,
    output_type: type[T] | None = None,
) -> Any:
    api_key = _doubleword_api_key()
    if not api_key:
        raise RuntimeError("Set DOUBLEWORD_API_KEY for direct Doubleword Nemotron")
    base = _env("DOUBLEWORD_BASE_URL") or "https://api.doubleword.ai/v1"
    return _build_openai_agent(
        _model_for_route("doubleword"),
        base_url=base,
        api_key=api_key,
        instructions=instructions,
        output_type=output_type,
    )


def _resolve_agent(
    instructions: str,
    output_type: type[T] | None = None,
) -> Any:
    """Pick the best Nemotron route from available credentials."""
    model = report_model()

    if any(model.startswith(p) for p in _DOUBLEWORD_ALIASES):
        if _doubleword_api_key():
            return _build_doubleword_direct_agent(instructions, output_type)
        if _nvidia_api_key():
            return _build_nvidia_agent(instructions, output_type)
        if _gateway_api_key():
            return _build_logfire_gateway_agent(instructions, output_type)
        raise RuntimeError(
            "Set DOUBLEWORD_API_KEY, NEMOTRON_API_KEY, or PYDANTIC_AI_GATEWAY_API_KEY for Nemotron"
        )

    if model.startswith("gateway/"):
        if _gateway_api_key():
            return _build_logfire_gateway_agent(instructions, output_type)
        raise RuntimeError("Set PYDANTIC_AI_GATEWAY_API_KEY or LOGFIRE_TOKEN for gateway models")

    if _nvidia_api_key():
        return _build_nvidia_agent(instructions, output_type)
    if _doubleword_api_key():
        return _build_doubleword_direct_agent(instructions, output_type)
    if _gateway_api_key():
        return _build_logfire_gateway_agent(instructions, output_type)
    raise RuntimeError("Set NEMOTRON_API_KEY, DOUBLEWORD_API_KEY, or PYDANTIC_AI_GATEWAY_API_KEY")


def build_chat_agent(instructions: str) -> Any:
    """Build a plain-text Pydantic AI Agent for conversational ops help."""
    if Agent is None:
        raise RuntimeError("pydantic-ai is not installed")
    return _resolve_agent(instructions)


def build_report_agent(output_type: type[T], instructions: str) -> Any:
    """Build a Pydantic AI Agent for offline reports (pre-live or round-end)."""
    if Agent is None:
        raise RuntimeError("pydantic-ai is not installed")
    return _resolve_agent(instructions, output_type)


def llm_route_label() -> str:
    """Human-readable route for logs and smoke tests."""
    model = report_model()
    model_name = _model_for_route("unknown")
    if any(model.startswith(p) for p in _DOUBLEWORD_ALIASES):
        if _doubleword_api_key():
            return f"doubleword ({model_name})"
        if _nvidia_api_key():
            return f"nvidia-direct ({model_name})"
        if _gateway_api_key():
            return f"logfire-gateway ({model_name})"
        return "unconfigured"
    if model.startswith("gateway/"):
        return f"logfire-gateway ({model_name})"
    if _nvidia_api_key():
        return f"nvidia-direct ({model_name})"
    if _doubleword_api_key():
        return f"doubleword ({model_name})"
    if _gateway_api_key():
        return f"logfire-gateway ({model_name})"
    return "unconfigured"
