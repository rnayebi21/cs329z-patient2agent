"""Bounded two-round investigation, fixed controls, self-review and specialist paths."""

import time
from dataclasses import asdict, dataclass, field

from patient2agent.agent.budget_diagnostics import DiagnosticUsage
from patient2agent.agent.compact import INSTRUCTIONS as TABLE_INSTRUCTIONS
from patient2agent.agent.compact import compact
from patient2agent.agent.review_runtime_v2 import run_bounded_review
from patient2agent.tasks.investigation import (
    AnalysisPlan,
    ComparisonRequest,
    InvestigationAnswer,
    all_requests,
)
from patient2agent.tools.investigation import AnalysisSession, inventory, packet

ARMS = ("fixed", "heuristic", "provenance_rules", "single", "self_review", "mas", "exhaustive")
COMMON = (
    "Work only from the supplied invented observation and analysis results. This is an "
    "analysis-selection benchmark, not a clinical diagnosis task. Honor each feature's "
    "requested reference, estimand, processing and sampling constraints. Never use future "
    "information. Matching and collection filters change the population being estimated. "
    "An inadmissible comparison cannot support a conclusion even when its number looks "
    "plausible. Distinguish missing evidence from stability. " + TABLE_INSTRUCTIONS
)
PLAN = COMMON + (
    " Select typed comparison requests within the stated remaining allowance. Do not "
    "exceed it. In the follow-up round, investigate the most consequential unresolved "
    "comparison or contradiction. You may return zero requests if all are resolved. "
    "Do not guess analysis receipts or invent results."
)
WRITER = COMMON + (
    " Answer all three requested features, using only executed analysis receipts as "
    "evidence. Report effect values exactly as computed, with their appropriate qualified "
    "direction; use null and insufficient for a valid comparison with inadequate data. "
    "If a required analysis was not executed, state that limitation and withhold the "
    "unsupported answer; use an empty evidence_ref if no appropriate receipt exists. "
    "Write a bounded synthesis of convergence, conflict and what cannot be inferred."
)


@dataclass(frozen=True, repr=False)
class InvestigationRun:
    answer: object | None = field(repr=False)
    status: str
    metrics: dict
    receipts: dict = field(repr=False)
    stages: dict
    plans: tuple = field(repr=False)


def preset(task, heuristic=False):
    result = []
    for feature in task.notes:
        available = inventory(task, feature)
        result.append(
            ComparisonRequest(
                feature=feature,
                reference="recent" if heuristic else "early",
                match_method=heuristic and len(available["methods"]) > 1,
                match_condition=heuristic and len(available["conditions"]) > 1,
                paired_only=heuristic and available["non_anchor_measurements"] > 0,
            )
        )
    return result


def provenance_rules(task):
    """Strong template-aware control reading only public notes, never private keys.

    These rules are specific to this authored note vocabulary, not validated on free
    clinical text. Keeping this control prevents a misleading agent-vs-weak-preset win.
    """
    return [
        ComparisonRequest(
            feature=feature,
            reference="recent" if "days 30–59" in note else "early",
            match_method="unbridged" in note,
            match_condition="distinct levels" in note,
            paired_only="anchor days only" in note,
        )
        for feature, note in task.notes.items()
    ]


async def run_investigation(task, *, mode, model, budget, prices=None, model_settings=None):
    if mode not in ARMS:
        raise ValueError("unknown investigation arm")
    started = time.monotonic()
    usage = DiagnosticUsage()
    session = AnalysisSession(task, allowance=48 if mode == "exhaustive" else 4)
    stages, plans = {}, []
    full = packet(task)
    deadline = started + budget.max_seconds

    async def call(stage, schema, instructions, request, writer=False):
        # Reserve one model call, output allowance, and 25% of the wall clock for writing.
        remaining = deadline - time.monotonic()
        if not writer and (
            usage.model_calls >= budget.max_model_calls - 1
            or remaining <= budget.max_seconds * 0.25
        ):
            stages[stage] = "reserved_for_writer"
            return None
        if remaining <= 0:
            stages[stage] = "timeout"
            return None
        stage_budget = budget.model_copy(
            update={
                "max_seconds": remaining if writer else remaining - budget.max_seconds * 0.25,
                "max_total_tokens": budget.max_total_tokens
                if writer
                else max(100, budget.max_total_tokens - budget.max_output_tokens),
            }
        )
        outcome = await run_bounded_review(
            task=task,
            instructions=instructions,
            request=compact({"task_id": task.task_id, **request}),
            output_type=schema,
            model=model,
            budget=stage_budget,
            prices=prices,
            model_settings=model_settings,
            usage=usage,
        )
        stages[stage] = outcome.metrics["failure_kind"] or outcome.status
        return outcome.response

    async def plan(stage, features, allowance, previous=()):
        response = await call(
            stage,
            AnalysisPlan,
            PLAN,
            {
                "stage": stage,
                "observation": packet(task, features),
                "analysis_allowance": allowance,
                "executed_results": [
                    r for r in session.receipts.values() if r["request"]["feature"] in features
                ],
                "earlier_plans": previous,
            },
        )
        if response is not None:
            plans.append({"stage": stage, **response.model_dump()})
            if len(response.requests) > allowance:
                stages[stage] = "analysis_plan_over_allowance"
            for request in response.requests[:allowance]:
                result = session.execute(request, features)
                if "error" in result:
                    stages[stage] = "analysis_scope_error"

    if mode in {"fixed", "heuristic", "provenance_rules"}:
        requests = (
            provenance_rules(task)
            if mode == "provenance_rules"
            else preset(task, mode == "heuristic")
        )
        for request in requests:
            session.execute(request)
        # The extra check is chosen by observed signal magnitude, not by hidden keys.
        available = list(session.receipts.values())
        largest = max(available, key=lambda r: abs(r["effect"] or 0))
        request = ComparisonRequest(**largest["request"])
        session.execute(
            request.model_copy(
                update={"reference": "recent" if request.reference == "early" else "early"}
            )
        )
    elif mode == "exhaustive":
        for feature in task.notes:
            for request in all_requests(feature):
                session.execute(request)
    elif mode == "mas":
        for feature in task.notes:
            await plan("specialist_" + feature, [feature], 1)
        await plan("evidence_reviewer", list(task.notes), 4 - session.calls, tuple(plans))
    else:
        await plan("investigator", list(task.notes), 3)
        if mode == "self_review":
            # Fresh context critiques the same public evidence; no private reference.
            critique = await call(
                "independent_check",
                AnalysisPlan,
                PLAN
                + " Critically audit prior analysis choices. Propose at most one useful repair.",
                {
                    "observation": full,
                    "analysis_allowance": 1,
                    "earlier_plans": plans,
                    "executed_results": list(session.receipts.values()),
                },
            )
            if critique is not None:
                plans.append({"stage": "independent_check", **critique.model_dump()})
        await plan("followup", list(task.notes), 4 - session.calls, tuple(plans))
    usage.tool_calls = session.calls
    answer = await call(
        "writer",
        InvestigationAnswer,
        WRITER,
        {
            "stage": "writer",
            "observation": full,
            "preparatory_plans": plans,
            "executed_results": list(session.receipts.values()),
        },
        writer=True,
    )
    complete = answer is not None and all(s == "complete" for s in stages.values())
    metrics = asdict(usage)
    metrics.update(
        elapsed_seconds=time.monotonic() - started,
        analysis_calls=session.calls,
        exhaustive_resource_control=mode == "exhaustive",
    )
    if not usage.billed_cost_available:
        metrics["billed_cost_usd"] = None
    return InvestigationRun(
        answer,
        "complete" if complete else "partial_or_failed",
        metrics,
        session.receipts,
        stages,
        tuple(plans),
    )
