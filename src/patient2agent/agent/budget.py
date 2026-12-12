"""Budget enforcement around every SDK model call, including repair attempts."""

import asyncio
import json
import math
import os
import re
import time
from dataclasses import dataclass, replace
from pathlib import Path

from agents import Model, ModelBehaviorError

from patient2agent.agent.config import RunBudget, TokenPrices


class BudgetExceeded(RuntimeError):
    pass


_INCOMPLETE_REASONS = ("max_output_tokens", "content_filter")
# ``openai.types.responses.ResponseError.code`` (openai 2.x), fixed vocabulary only.
_FAILED_CODES = frozenset(
    {
        "server_error",
        "rate_limit_exceeded",
        "invalid_prompt",
        "data_residency_mismatch",
        "bio_policy",
        "misalignment_policy_violation",
        "vector_store_timeout",
    }
)
# Codes worth retrying; policy and prompt rejections are deterministic.
_TRANSIENT_FAILED_CODES = frozenset({"server_error", "rate_limit_exceeded", "vector_store_timeout"})
_CODE = re.compile(r"\bcode=['\"]?([a-z_]+)")
RETRY_BACKOFF_SECONDS = (5, 15, 45)
_BEHAVIOUR_MARKERS = (
    ("response.failed", "response_failed"),
    ("Invalid JSON", "invalid_json_output"),
    ("did not produce", "no_final_output"),
    ("Tool ", "tool_call_error"),
)


FAILURE_LOG_ENV = "P2A_FAILURE_LOG"
_OPAQUE = re.compile(r"\b[a-z]_[0-9a-f]{8,}\b")


def scrubbed_failure_message(exc: BaseException, limit: int = 600) -> str:
    """Provider failure text with opaque IDs and every digit removed, for local diagnosis.

    Digits are dropped, so no measured value, day or count can survive. Analyte names
    could in principle be echoed; the text is therefore written only to the local file
    named by ``P2A_FAILURE_LOG``, never to experiment summaries or the repository.
    """
    text = _OPAQUE.sub("<id>", str(exc))
    return re.sub(r"\d", "#", text)[:limit]


def record_failure_detail(exc: BaseException, attempt: int) -> None:
    path = os.environ.get(FAILURE_LOG_ENV)
    if not path:
        return
    entry = {
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kind": behaviour_error_kind(exc),
        "attempt": attempt,
        "message": scrubbed_failure_message(exc),
    }
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")


def behaviour_error_kind(exc: BaseException) -> str:
    """A static label for an SDK ModelBehaviorError; never echoes the message.

    The label comes from a fixed vocabulary of SDK event names and provider reason
    enums, so it is safe to persist for real-data runs.
    """
    text = str(exc)
    if "response.incomplete" in text:
        for reason in _INCOMPLETE_REASONS:
            if f"reason='{reason}'" in text:
                return f"incomplete:{reason}"
        return "incomplete:other"
    if "response.failed" in text:
        match = _CODE.search(text)
        code = match.group(1) if match else None
        return f"response_failed:{code}" if code in _FAILED_CODES else "response_failed"
    for marker, label in _BEHAVIOUR_MARKERS:
        if marker in text:
            return label
    return "other"


def is_transient_failure(kind: str) -> bool:
    """Retry ``response.failed`` without a code, or with a transient code."""
    if kind == "response_failed":
        return True
    return kind.startswith("response_failed:") and kind.split(":", 1)[1] in (
        _TRANSIENT_FAILED_CODES
    )


@dataclass
class UsageLedger:
    model_calls: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    billed_cost_usd: float = 0.0
    # Sum of each attempt's conservative bound; distinct from price estimates/billing.
    budgeted_cost_usd: float = 0.0
    billed_cost_available: bool = True
    tool_budget_exhausted: bool = False
    response_failed_retries: int = 0
    # Unknown attempts retain their full token reservation; measured totals stay measured.
    unmeasured_tokens_reserved: int = 0


class BudgetedModel(Model):
    def __init__(
        self,
        model: Model,
        budget: RunBudget,
        prices: TokenPrices,
        usage: UsageLedger,
        retries_on_response_failed: int = 3,
    ):
        self.model, self.budget, self.prices, self.usage = model, budget, prices, usage
        self.retries_on_response_failed = retries_on_response_failed
        # Provider-measured size of the previous request, used to anchor the next estimate.
        self._previous: tuple[int, int, int] | None = None  # (bytes, input tok, output tok)

    def _input_estimate(self, size: int) -> int:
        """Conservative token estimate for the next request.

        Without history, count every UTF-8 byte as a token (+2048 envelope). With
        history, the previous request's provider-reported input and output tokens are
        exact, and only the bytes appended since are counted byte-per-token. This keeps
        the bound conservative without reserving ~3x the real prompt on every turn.
        """
        ratio = self.budget.reserve_tokens_per_byte
        if self._previous is not None:
            previous_bytes, previous_in, previous_out = self._previous
            if size >= previous_bytes:
                return previous_in + previous_out + int((size - previous_bytes) * ratio) + 2048
        return int(size * ratio) + 2048

    async def get_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        **kwargs,
    ):
        usage, budget = self.usage, self.budget
        payload = {
            "instructions": system_instructions,
            "input": input,
            "tools": [getattr(tool, "params_json_schema", {}) for tool in tools],
            "output_schema": output_schema.json_schema() if output_schema else None,
        }
        serialized = json.dumps(payload, default=str, ensure_ascii=False).encode()
        if len(serialized) > budget.max_input_bytes:
            raise BudgetExceeded("input byte budget exhausted")
        # UTF-8 bytes plus envelope allowance is deliberately conservative for text.
        # This harness has no images, audio, hosted tools, or hidden server conversation.
        input_reserve = self._input_estimate(len(serialized))
        for attempt in range(1 + self.retries_on_response_failed):
            # Every transport attempt consumes the same run budget. A failed request
            # may have generated billable output even when its usage was not returned.
            if usage.model_calls >= budget.max_model_calls:
                raise BudgetExceeded("model call budget exhausted")
            remaining_tokens = (
                budget.max_total_tokens
                - usage.input_tokens
                - usage.output_tokens
                - usage.unmeasured_tokens_reserved
            )
            token_cap = min(budget.max_output_tokens, remaining_tokens - input_reserve)
            spent = max(usage.budgeted_cost_usd, usage.estimated_cost_usd, usage.billed_cost_usd)
            remaining_cost = budget.max_spend_usd - spent - input_reserve * self.prices.input_usd
            spend_cap = (
                int(remaining_cost / self.prices.output_usd)
                if self.prices.output_usd
                else budget.max_output_tokens  # unpriced output cannot exhaust spend
            )
            if remaining_cost < 0 or spend_cap < 128:
                raise BudgetExceeded("spending budget exhausted")
            if token_cap < 128:
                raise BudgetExceeded("token budget exhausted")
            output_cap = min(token_cap, spend_cap)
            if attempt:
                backoff = RETRY_BACKOFF_SECONDS[min(attempt - 1, len(RETRY_BACKOFF_SECONDS) - 1)]
                await asyncio.sleep(backoff)
                usage.response_failed_retries += 1
            usage.model_calls += 1
            reservation = (
                input_reserve * self.prices.input_usd + output_cap * self.prices.output_usd
            )
            usage.estimated_cost_usd += reservation
            usage.budgeted_cost_usd = spent + reservation
            usage.unmeasured_tokens_reserved += input_reserve + output_cap
            try:
                response = await self.model.get_response(
                    system_instructions,
                    input,
                    replace(model_settings, max_tokens=output_cap),
                    tools,
                    output_schema,
                    handoffs,
                    tracing,
                    **kwargs,
                )
                break
            except ModelBehaviorError as exc:
                usage.billed_cost_available = False
                record_failure_detail(exc, attempt)
                # Retain this attempt's full reservation. A later successful response
                # cannot establish what an earlier failed request cost. Retry only
                # when a fresh reservation fits; never rely on a lagging session meter.
                if attempt < self.retries_on_response_failed and is_transient_failure(
                    behaviour_error_kind(exc)
                ):
                    continue
                raise
            except BaseException:
                usage.billed_cost_available = False
                raise
        measured = response.usage
        if measured.input_tokens + measured.output_tokens <= 0:
            usage.billed_cost_available = False
            raise BudgetExceeded("provider omitted token usage; cannot safely continue")
        usage.input_tokens += measured.input_tokens
        usage.output_tokens += measured.output_tokens
        usage.unmeasured_tokens_reserved -= input_reserve + output_cap
        self._previous = (len(serialized), measured.input_tokens, measured.output_tokens)
        actual_estimate = (
            measured.input_tokens * self.prices.input_usd
            + measured.output_tokens * self.prices.output_usd
        )
        raw = response.raw_usage or {}
        billed = raw.get("cost")
        actual_bound = actual_estimate
        if isinstance(billed, int | float) and math.isfinite(billed) and billed >= 0:
            usage.billed_cost_usd += billed
            actual_bound = max(actual_estimate, billed)
        else:
            usage.billed_cost_available = False
        usage.estimated_cost_usd += actual_estimate - reservation
        usage.budgeted_cost_usd += actual_bound - reservation
        if (
            usage.input_tokens + usage.output_tokens + usage.unmeasured_tokens_reserved
            > budget.max_total_tokens
        ):
            raise BudgetExceeded("reported token usage exceeded budget")
        if (
            max(usage.budgeted_cost_usd, usage.estimated_cost_usd, usage.billed_cost_usd)
            > budget.max_spend_usd
        ):
            raise BudgetExceeded("reported cost exceeded budget")
        return response

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError("streaming is not enabled for evidence-verified reports")
