# /// script
# requires-python = ">=3.10"
# dependencies = ["pydantic-ai-slim[openai]"]
# ///
import os
import sys

from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.gateway import gateway_provider

api_key = os.environ.get("PYDANTIC_AI_GATEWAY_API_KEY")
if not api_key:
    raise SystemExit("Set PYDANTIC_AI_GATEWAY_API_KEY")

provider = gateway_provider(
    "openai",
    route="doubleword",
    api_key=api_key,
    base_url="https://gateway-eu.pydantic.dev/proxy",
)
model = OpenAIChatModel("deepseek-ai/DeepSeek-V4-Flash", provider=provider)

agent = Agent(model)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
print(agent.run_sync("Hello!").output)
