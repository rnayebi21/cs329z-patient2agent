"""Synthetic, observation-only investigation contract; no reference travels with it."""

import itertools
from typing import Literal, Self

from pydantic import Field, model_validator

from patient2agent.record.models import FrozenModel
from patient2agent.views.patient import PatientView


class SampleContext(FrozenModel):
    measurement_id: str
    method: str
    condition: str
    known_day: int


class InvestigationTask(FrozenModel):
    task_id: str
    observation: PatientView
    context: tuple[SampleContext, ...]
    notes: dict[str, str]
    anchor_days: tuple[int, ...]
    threshold: float = Field(default=2.0, gt=0)

    @property
    def numerical_task(self):
        return self

    @model_validator(mode="after")
    def bounded(self) -> Self:
        view = self.observation
        if not view.synthetic or not view.consented:
            raise ValueError("unverified real annotations are not supported")
        if view.policy.start_day != 0 or view.policy.cutoff_day != 89:
            raise ValueError("this protocol requires the fixed synthetic observation window")
        if any(v.day is None or not 0 <= v.day <= 89 for v in view.visits):
            raise ValueError("measurement outside observation window")
        ids = {m.id for m in view.measurements}
        if {c.measurement_id for c in self.context} != ids or len(self.context) != len(ids):
            raise ValueError("contexts must match visible measurements exactly")
        if any(c.known_day > 89 for c in self.context):
            raise ValueError("post-cutoff annotation")
        if set(self.notes) != {a.id for a in view.analytes}:
            raise ValueError("one provenance note per feature required")
        if any(d < 0 or d > 89 for d in self.anchor_days):
            raise ValueError("post-cutoff collection anchor")
        return self


class ComparisonRequest(FrozenModel):
    feature: str
    reference: Literal["early", "recent"]
    match_method: bool
    match_condition: bool
    paired_only: bool


def all_requests(feature):
    """Public finite tool catalogue; independent of any reference or candidate answer."""
    for ref, method, condition, paired in itertools.product(
        ("early", "recent"), (False, True), (False, True), (False, True)
    ):
        yield ComparisonRequest(
            feature=feature,
            reference=ref,
            match_method=method,
            match_condition=condition,
            paired_only=paired,
        )


class AnalysisPlan(FrozenModel):
    requests: tuple[ComparisonRequest, ...] = Field(max_length=4)
    rationale: str = Field(max_length=1400)


class Finding(FrozenModel):
    feature: str
    direction: Literal["increase", "decrease", "stable", "insufficient"]
    effect: float | None
    evidence_ref: str = Field(max_length=100)
    qualification: str = Field(max_length=700)


class InvestigationAnswer(FrozenModel):
    findings: tuple[Finding, ...] = Field(max_length=3)
    synthesis: str = Field(max_length=1800)
    limitations: tuple[str, ...] = Field(max_length=5)


class ProtocolCritique(FrozenModel):
    blocking_issues: tuple[str, ...]
    other_issues: tuple[str, ...]
    recommended_changes: tuple[str, ...]
    assessment: str
