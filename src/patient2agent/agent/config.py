"""Explicit model, transport, and resource limits. No implicit model defaults."""

from typing import Literal

from pydantic import Field

from patient2agent.record.models import FrozenModel


class RunBudget(FrozenModel):
    max_model_calls: int = Field(default=12, ge=1, le=100)
    max_tool_calls: int = Field(default=32, ge=1, le=1000)
    max_total_tokens: int = Field(default=100000, ge=100)
    max_output_tokens: int = Field(default=1600, ge=128)
    max_input_bytes: int = Field(default=100000, ge=1000)
    max_seconds: float = Field(default=120, gt=0, le=3600)
    max_spend_usd: float = Field(default=1.0, gt=0)
    # Tokens reserved per unmeasured request byte before the provider reports usage.
    # 1.0 is the conservative default; a lower value must come from measured
    # provider token counts (E16 calibration), never from a guess.
    reserve_tokens_per_byte: float = Field(default=1.0, gt=0, le=1.0)


class ProviderConfig(FrozenModel):
    model: str = Field(min_length=1, max_length=160)
    transport: Literal["responses", "chat"] = "responses"
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = "low"
    providers: tuple[str, ...] = ()
    request_timeout: float = Field(default=45, gt=0)


class TokenPrices(FrozenModel):
    input_usd: float = Field(default=0, ge=0)
    output_usd: float = Field(default=0, ge=0)
