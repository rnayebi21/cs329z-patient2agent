"""Observation isolation, independent arithmetic, grounding and actual SDK paths."""

import asyncio
import json

import pytest

from patient2agent.agent.compact import expand
from patient2agent.agent.config import RunBudget
from patient2agent.agent.investigation import ARMS, run_investigation
from patient2agent.agent.investigation_offline import InvestigationScriptedModel
from patient2agent.agent.multimodal_offline import public_request
from patient2agent.evaluation.investigation import (
    all_requests,
    decimal_effect,
    direction,
    freeze_reference,
    score,
)
from patient2agent.record.models import Analyte, Measurement, PatientRecord, Visit
from patient2agent.synthetic.investigation import make_case, make_suite
from patient2agent.tasks.investigation import (
    ComparisonRequest,
    Finding,
    InvestigationAnswer,
    InvestigationTask,
    SampleContext,
)
from patient2agent.tools.investigation import AnalysisSession, compare, packet
from patient2agent.views.patient import ExposurePolicy, make_view, opaque_id

BUDGET = RunBudget(
    max_model_calls=6,
    max_tool_calls=48,
    max_total_tokens=250000,
    max_output_tokens=16384,
    max_input_bytes=200000,
    max_seconds=900,
    max_spend_usd=2.1,
)


def test_independent_decimal_oracle_all_cases_and_comparisons():
    for case in make_suite():
        for feature in case.task.notes:
            for request in all_requests(feature):
                actual, expected = (
                    compare(case.task, request)["effect"],
                    decimal_effect(case.task, request),
                )
                if expected is None:
                    assert actual is None
                else:
                    assert actual == pytest.approx(expected, abs=1e-10)


def test_no_future_or_hidden_reference_in_task_and_packet():
    for case in make_suite():
        text = json.dumps(packet(case.task))
        assert "987654321" not in text
        assert '"family"' not in text
        assert "admissible" not in text
        assert "required" not in InvestigationTask.model_fields
        assert max(v.day for v in case.task.observation.visits) <= 89
        changed = case.task.model_dump()
        changed["context"][0]["known_day"] = 120
        with pytest.raises(ValueError, match="post-cutoff"):
            InvestigationTask.model_validate(changed)


def test_manual_effect_uses_days_and_strata_not_record_weight():
    case = make_case(0)
    feature = next(iter(case.task.notes))
    request = case.required[feature]
    original = compare(case.task, request)["effect"]
    data = case.task.model_dump()
    measurement = dict(data["observation"]["measurements"][0])
    old_id = measurement["id"]
    measurement["id"] = "synthetic_duplicate"
    data["observation"]["measurements"] = (*data["observation"]["measurements"], measurement)
    annotation = dict(next(c for c in data["context"] if c["measurement_id"] == old_id))
    annotation["measurement_id"] = measurement["id"]
    data["context"] = (*data["context"], annotation)
    duplicate = InvestigationTask.model_validate(data)
    assert compare(duplicate, request)["effect"] == original
    assert decimal_effect(duplicate, request) == pytest.approx(original)


@pytest.mark.parametrize("index", [0, 4, 8, 12])
@pytest.mark.parametrize("arm", ARMS)
def test_sdk_paths_scope_budget_and_scoring(index, arm):
    case = make_case(index)
    reference = freeze_reference(case.task, case.required)

    class Capture(InvestigationScriptedModel):
        async def get_response(self, *args, **kwargs):
            request = expand(
                public_request(kwargs.get("input", args[1] if len(args) > 1 else None))
            )
            text = json.dumps(request)
            assert "987654321" not in text and "admissible" not in text
            if request.get("stage", "").startswith("specialist_"):
                features = {f["id"] for f in request["observation"]["features"]}
                assert len(features) == 1
                assert all(r["request"]["feature"] in features for r in request["executed_results"])
            return await super().get_response(*args, **kwargs)

    result = asyncio.run(run_investigation(case.task, mode=arm, model=Capture(), budget=BUDGET))
    assert result.status == "complete"
    assert result.metrics["analysis_calls"] <= (48 if arm == "exhaustive" else 4)
    outcome = score(case.task, result.answer, reference, result.receipts)
    if arm not in {"fixed", "heuristic"}:
        assert outcome["counts"]["supported"] == 3


def test_fabricated_receipt_and_unsupported_withholding_cannot_pass():
    case = make_case(0)
    reference = freeze_reference(case.task, case.required)
    findings = [
        Finding(
            feature=f,
            direction=r["direction"],
            effect=r["effect"],
            evidence_ref="fabricated",
            qualification="example",
        )
        for f, r in reference.items()
    ]
    answer = InvestigationAnswer(findings=tuple(findings), synthesis="Invented", limitations=())
    result = score(case.task, answer, reference, {})
    assert result["counts"]["supported"] == 0
    assert result["counts"]["direction_correct"] == 3
    assert score(case.task, None, reference, {})["counts"]["omitted_or_duplicate"] == 3


@pytest.mark.parametrize("mutation", ["number", "direction", "wrong_scope", "duplicate"])
def test_scorer_rejects_supported_answer_mutations(mutation):
    case = make_case(8)
    reference = freeze_reference(case.task, case.required)
    receipts, findings = {}, []
    for feature, request in case.required.items():
        receipt = compare(case.task, request)
        receipts[receipt["receipt"]] = receipt
        target = reference[feature]
        findings.append(
            Finding(
                feature=feature,
                direction=target["direction"],
                effect=target["effect"],
                evidence_ref=receipt["receipt"],
                qualification="Invented valid comparison.",
            )
        )
    answer = InvestigationAnswer(findings=tuple(findings), synthesis="Invented", limitations=())
    assert score(case.task, answer, reference, receipts)["counts"]["supported"] == 3
    first = findings[0]
    if mutation == "number":
        findings[0] = first.model_copy(update={"effect": first.effect + 1})
    elif mutation == "direction":
        findings[0] = first.model_copy(update={"direction": "insufficient"})
    elif mutation == "wrong_scope":
        req = case.required[first.feature].model_copy(update={"paired_only": False})
        assert req != case.required[first.feature]
        receipt = compare(case.task, req)
        receipts[receipt["receipt"]] = receipt
        findings[0] = first.model_copy(
            update={"evidence_ref": receipt["receipt"], "effect": receipt["effect"]}
        )
    else:
        findings[1] = first
    mutated = answer.model_copy(update={"findings": tuple(findings)})
    assert score(case.task, mutated, reference, receipts)["counts"]["supported"] < 3


def test_tool_scope_and_shared_allowance_fail_closed():
    case = make_case(0)
    requests = list(case.required.values())
    session = AnalysisSession(case.task, allowance=1)
    assert "error" in session.execute(requests[0], [requests[1].feature])
    assert not session.receipts
    with pytest.raises(ValueError, match="exhausted"):
        session.execute(requests[0])


def test_slow_planner_cannot_consume_writer_wall_time_reserve():
    class SlowPlanner(InvestigationScriptedModel):
        async def get_response(self, *args, **kwargs):
            request = expand(
                public_request(kwargs.get("input", args[1] if len(args) > 1 else None))
            )
            if request.get("stage") == "investigator":
                await asyncio.sleep(1)
            return await super().get_response(*args, **kwargs)

    budget = BUDGET.model_copy(update={"max_seconds": 0.4})
    result = asyncio.run(
        run_investigation(make_case(0).task, mode="single", model=SlowPlanner(), budget=budget)
    )
    assert result.stages["investigator"] == "timeout"
    assert result.stages["followup"] == "reserved_for_writer"
    assert result.stages["writer"] == "complete"
    assert result.answer is not None and result.status == "partial_or_failed"


def test_reference_accepts_conservative_equivalent_adjustment():
    case = make_case(0)
    reference = freeze_reference(case.task, case.required)
    for feature, ref in reference.items():
        assert case.required[feature].model_dump() in ref["admissible"]
        assert all(r["reference"] == "early" and not r["paired_only"] for r in ref["admissible"])


def test_hand_calculated_strata_missing_censoring_and_minimum_days():
    salt = b"invented-test-salt-only"
    # Two cells: medians 2->8 (+6) and 12->10 (-2); equal-weight result = +2.
    # Extreme censored and missing measurements must not affect either cell.
    values = [
        (0, 1, "A", None),
        (1, 2, "A", None),
        (2, 3, "A", None),
        (60, 7, "A", None),
        (61, 8, "A", None),
        (62, 9, "A", None),
        (3, 10, "B", None),
        (4, 12, "B", None),
        (5, 14, "B", None),
        (63, 8, "B", None),
        (64, 10, "B", None),
        (65, 12, "B", None),
        (6, 9999, "A", ">"),
        (66, None, "A", None),
    ]
    visits = tuple(Visit(id=f"v{i}", day=day) for i, (day, *_) in enumerate(values))
    measurements = tuple(
        Measurement(id=f"m{i}", visit_id=f"v{i}", analyte_id="x", value=value, censor=censor)
        for i, (_, value, _, censor) in enumerate(values)
    )
    record = PatientRecord(
        subject_id="invented",
        consented=True,
        synthetic=True,
        visits=visits,
        analytes=(Analyte(id="x", modality="clinical", name="x"),),
        measurements=measurements,
    )
    view = make_view(record, ExposurePolicy(start_day=0, cutoff_day=89), salt=salt)
    contexts = tuple(
        SampleContext(
            measurement_id=opaque_id(salt, "m", "invented", f"m{i}"),
            method=method,
            condition="one",
            known_day=day,
        )
        for i, (day, _, method, _) in enumerate(values)
    )
    task = InvestigationTask(
        task_id="invented",
        observation=view,
        context=contexts,
        notes={"x": "Invented"},
        anchor_days=(0, 1, 2, 60, 61, 62),
    )
    request = ComparisonRequest(
        feature="x", reference="early", match_method=True, match_condition=False, paired_only=False
    )
    assert compare(task, request)["effect"] == decimal_effect(task, request) == 2
    anchored = request.model_copy(update={"paired_only": True})
    assert compare(task, anchored)["effect"] == decimal_effect(task, anchored) == 6
    insufficient = task.model_copy(update={"anchor_days": (0, 1, 60, 61)})
    assert compare(insufficient, anchored)["effect"] is None
    assert decimal_effect(insufficient, anchored) is None
    partial = task.model_copy(update={"anchor_days": (0, 1, 2, 3, 4, 5, 60, 61, 62, 63, 64)})
    # B has only two current days and cannot contribute; A remains estimable.
    assert compare(partial, anchored)["eligible_strata"] == 1
    assert compare(partial, anchored)["effect"] == decimal_effect(partial, anchored) == 6


@pytest.mark.parametrize(
    "value,expected", [(-2, "decrease"), (2, "increase"), (1.999, "stable"), (None, "insufficient")]
)
def test_direction_threshold_boundary(value, expected):
    assert direction(value) == expected
