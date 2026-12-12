"""Versioned bounded runtime with content-free admission diagnostics."""

import asyncio
import json
import os
import time
from dataclasses import asdict, dataclass, field

from agents import (
    Agent,
    AgentOutputSchema,
    MaxTurnsExceeded,
    ModelBehaviorError,
    ModelSettings,
    RunConfig,
    Runner,
    gen_trace_id,
    trace,
)
from agents import _debug as sdk_debug
from openai import APIStatusError

from patient2agent.agent.budget import (
    BudgetExceeded,
    behaviour_error_kind,
)
from patient2agent.agent.budget_diagnostics import DiagnosticBudgetedModel, DiagnosticUsage
from patient2agent.agent.config import TokenPrices
from patient2agent.agent.tracing import ROUTER, TraceCollector, install_local_tracing
from patient2agent.evaluation.policy import POLICY_VERSION, require_evaluation_scope


@dataclass(frozen=True, repr=False)
class ReviewRun:
    response: object | None = field(repr=False)
    status: str
    metrics: dict
    analyses: tuple = field(default=(), repr=False)


def check_review_scope(task, split, settings):
    synthetic = task.numerical_task.observation.synthetic
    require_evaluation_scope(
        policy_version=POLICY_VERSION,
        cohort="synthetic" if synthetic else "real",
        split="development" if synthetic and split is None else split,
    )
    if not synthetic:
        # Submission-only edit: the research checkout imports its real-data hosted-use
        # policy here. That module is not distributed; this package refuses real data.
        raise PermissionError("this reproducibility package accepts invented records only")
    if (
        os.environ.get("P2A_FAILURE_LOG")
        or not sdk_debug.DONT_LOG_MODEL_DATA
        or not sdk_debug.DONT_LOG_TOOL_DATA
        or any(
            name in os.environ and os.environ[name].lower() not in {"true", "1"}
            for name in ("OPENAI_AGENTS_DONT_LOG_MODEL_DATA", "OPENAI_AGENTS_DONT_LOG_TOOL_DATA")
        )
    ):
        raise ValueError("review requires participant-data logging disabled")
    settings = settings or ModelSettings(store=False, parallel_tool_calls=False)
    if settings.store is not False or settings.parallel_tool_calls not in (False, None):
        raise ValueError("review requires storage disabled and no parallel opt-in")
    return settings


async def run_bounded_review(
    *,
    task,
    instructions,
    request,
    output_type,
    model,
    budget,
    prices=None,
    model_settings=None,
    split=None,
    tools=(),
    usage=None,
    turns=1,
):
    settings = check_review_scope(task, split, model_settings)
    usage = usage or DiagnosticUsage()
    usage.last_guard_reason = None
    schema = AgentOutputSchema(output_type, strict_json_schema=True)
    agent = Agent(
        name="BoundedReview",
        instructions=instructions,
        model=DiagnosticBudgetedModel(
            model, budget, prices or TokenPrices(), usage, retries_on_response_failed=0
        ),
        model_settings=settings,
        tools=list(tools),
        output_type=schema,
    )
    install_local_tracing()
    trace_id = gen_trace_id()
    collector = TraceCollector(trace_id, "structural")
    ROUTER.register(collector)
    status, response, failure = "complete", None, None
    started = time.monotonic()
    try:
        with trace(
            "BoundedReview",
            trace_id=trace_id,
            metadata={"synthetic": task.numerical_task.observation.synthetic},
        ):
            async with asyncio.timeout(budget.max_seconds):
                result = await Runner.run(
                    agent,
                    json.dumps(request, allow_nan=False),
                    max_turns=min(turns, budget.max_model_calls),
                    run_config=RunConfig(
                        tracing_disabled=False, trace_include_sensitive_data=False
                    ),
                )
                response = output_type.model_validate_json(
                    result.final_output.model_dump_json(), strict=True
                )
    except asyncio.CancelledError:
        raise
    except BudgetExceeded:
        status = "budget_exhausted"
        failure = (
            "tool_budget"
            if usage.tool_budget_exhausted
            else usage.last_guard_reason or "other_guard"
        )
    except MaxTurnsExceeded:
        status, failure = "budget_exhausted", "turns"
    except TimeoutError:
        status, failure = "budget_exhausted", "timeout"
    except Exception as error:
        status = "budget_exhausted" if usage.tool_budget_exhausted else "invalid_or_failed"
        if usage.tool_budget_exhausted:
            failure = "tool_budget"
        elif isinstance(error, ModelBehaviorError):
            failure = behaviour_error_kind(error)
        elif isinstance(error, APIStatusError) and 100 <= error.status_code <= 599:
            failure = f"http_{error.status_code}"
        else:
            failure = "provider_or_contract_error"
    finally:
        ROUTER.unregister(trace_id)
    metrics = asdict(usage)
    metrics.update(
        elapsed_seconds=time.monotonic() - started,
        failure_kind=failure,
        trace_spans=len(collector.records),
        contract_diagnostics={},
    )
    if not usage.billed_cost_available:
        metrics["billed_cost_usd"] = None
    return ReviewRun(response, status, metrics)
