"""OpenRouter adapter using the SDK's explicit model transport implementations."""

import json
import os
import re
import urllib.request
from dataclasses import dataclass

from agents import Model, ModelSettings, OpenAIChatCompletionsModel, OpenAIResponsesModel
from openai import AsyncOpenAI
from openai.types.shared import Reasoning

from patient2agent.agent.config import ProviderConfig, TokenPrices

BASE_URL = "https://openrouter.ai/api/v1"
SUPPORTED_MODEL_PREFIXES = ("openai/", "anthropic/", "google/gemini-")


def available_models() -> list[dict]:
    """Public catalogue only. Credentials and patient data are never needed."""
    request = urllib.request.Request(f"{BASE_URL}/models", headers={"Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=20) as response:
        payload = response.read(8_000_001)
    if len(payload) > 8_000_000:
        raise ValueError("model catalogue exceeds the size limit")
    return json.loads(payload)["data"]


@dataclass
class Provider:
    client: AsyncOpenAI
    model: Model
    settings: ModelSettings
    prices: TokenPrices
    config: ProviderConfig

    async def close(self) -> None:
        await self.client.close()


def openrouter(config: ProviderConfig, *, api_key: str | None = None) -> Provider:
    """Resolve capabilities and cap token prices before any inference request.

    Catalogue support is a preflight check, not proof of endpoint compatibility or
    model quality. New Anthropic/Gemini support uses stateless Responses so signed
    reasoning can be replayed without the Chat adapter dropping reasoning_details.
    """
    if not config.model.startswith(SUPPORTED_MODEL_PREFIXES):
        raise ValueError("select an explicit OpenAI, Anthropic, or Gemini model ID")
    if config.transport == "chat" and not config.model.startswith("openai/"):
        raise ValueError("Anthropic and Gemini require the Responses transport")
    # Older catalogue IDs used both gemini-1.5-pro and gemini-pro-1.5 ordering.
    gemini_version = re.match(
        r"google/gemini-(?:(?:pro|flash(?:-lite)?)-)?(\d+)(?:[.-]|$)", config.model
    )
    if gemini_version and int(gemini_version.group(1)) < 3:
        raise ValueError("combined tools and structured output require Gemini 3 or newer")
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise ValueError("set OPENROUTER_API_KEY or pass api_key explicitly")
    entry = next((m for m in available_models() if m["id"] == config.model), None)
    if entry is None:
        raise ValueError("configured model ID was not found in the provider catalogue")
    required = {"tools", "structured_outputs"}
    if config.reasoning_effort is not None:
        required.add("reasoning")
    if not required.issubset(entry.get("supported_parameters", [])):
        raise ValueError("configured model does not advertise the required capabilities")
    reasoning = entry.get("reasoning") or {}
    efforts = reasoning.get("supported_efforts")
    if config.reasoning_effort is not None:
        if efforts is not None and config.reasoning_effort not in efforts:
            raise ValueError("configured reasoning effort is not supported by this model")
        if config.reasoning_effort == "none" and reasoning.get("mandatory"):
            raise ValueError("configured model requires reasoning")
    pricing = entry.get("pricing", {})
    tiers = [pricing, *pricing.get("overrides", [])]
    bounds = []
    for tier in tiers:
        # Validate every tier before max(): NaN and negative overrides can otherwise
        # be silently hidden by a valid base price, weakening budget reservations.
        bounds.append(
            TokenPrices(
                input_usd=float(tier.get("prompt", pricing["prompt"])),
                output_usd=float(tier.get("completion", pricing["completion"])),
            )
        )
        if float(tier.get("request", pricing.get("request", 0))) != 0:
            raise ValueError("per-request priced models require a separate budget policy")
    prices = TokenPrices(
        input_usd=max(bound.input_usd for bound in bounds),
        output_usd=max(bound.output_usd for bound in bounds),
    )
    routing = {
        "allow_fallbacks": False,
        "require_parameters": True,
        "data_collection": "deny",
        "zdr": True,
        "max_price": {"prompt": prices.input_usd * 1e6, "completion": prices.output_usd * 1e6},
    }
    if config.providers:
        routing["only"] = list(config.providers)
    client = AsyncOpenAI(
        api_key=key, base_url=BASE_URL, max_retries=0, timeout=config.request_timeout
    )
    model_class = (
        OpenAIResponsesModel if config.transport == "responses" else OpenAIChatCompletionsModel
    )
    model = model_class(model=config.model, openai_client=client)
    settings = ModelSettings(
        # OpenRouter's Sol endpoints do not advertise this parameter. All tools are
        # read-only; the harness counts each invocation before executing any work.
        parallel_tool_calls=None,
        store=False,
        include_usage=True,
        preserve_raw_usage=True,
        reasoning=Reasoning(effort=config.reasoning_effort) if config.reasoning_effort else None,
        # Stateless tool turns must retain opaque reasoning returned by the provider.
        response_include=["reasoning.encrypted_content"]
        if config.transport == "responses"
        else None,
        extra_body={"provider": routing},
    )
    return Provider(client, model, settings, prices, config)
