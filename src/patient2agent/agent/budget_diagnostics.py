"""New budget adapter with fixed, content-free guard reasons; historical code intact."""

import json
from dataclasses import dataclass, field

from patient2agent.agent.budget import BudgetedModel, BudgetExceeded, UsageLedger

REASONS = {
    "input byte budget exhausted": "input_bytes",
    "model call budget exhausted": "model_calls",
    "spending budget exhausted": "spend_admission",
    "token budget exhausted": "token_admission",
    "provider omitted token usage; cannot safely continue": "missing_usage",
    "reported token usage exceeded budget": "reported_tokens",
    "reported cost exceeded budget": "reported_cost",
}


@dataclass
class DiagnosticUsage(UsageLedger):
    guard_counts: dict[str, int] = field(default_factory=dict)
    last_guard_reason: str | None = None
    maximum_request_bytes: int = 0
    maximum_input_reservation_tokens: int = 0


class DiagnosticBudgetedModel(BudgetedModel):
    def _input_estimate(self, size):
        estimate = super()._input_estimate(size)
        self.usage.maximum_input_reservation_tokens = max(
            self.usage.maximum_input_reservation_tokens, estimate
        )
        return estimate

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
        payload = {
            "instructions": system_instructions,
            "input": input,
            "tools": [getattr(t, "params_json_schema", {}) for t in tools],
            "output_schema": output_schema.json_schema() if output_schema else None,
        }
        self.usage.maximum_request_bytes = max(
            self.usage.maximum_request_bytes,
            len(json.dumps(payload, default=str, ensure_ascii=False).encode()),
        )
        try:
            return await super().get_response(
                system_instructions,
                input,
                model_settings,
                tools,
                output_schema,
                handoffs,
                tracing,
                **kwargs,
            )
        except BudgetExceeded as error:
            reason = REASONS.get(str(error), "other_guard")
            self.usage.last_guard_reason = reason
            self.usage.guard_counts[reason] = self.usage.guard_counts.get(reason, 0) + 1
            raise
