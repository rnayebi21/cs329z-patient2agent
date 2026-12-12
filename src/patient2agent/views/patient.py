"""Copy only permitted measurements into an immutable, identifier-blinded view."""

import hashlib
import hmac
import json
import re

from pydantic import Field, model_validator

from patient2agent.record.models import (
    MODALITIES,
    Analyte,
    FrozenModel,
    Measurement,
    Modality,
    PatientRecord,
    Visit,
)


class ExposurePolicy(FrozenModel):
    start_day: int | None = None
    cutoff_day: int | None = None
    modalities: tuple[Modality, ...] = MODALITIES
    time_resolution: str = Field(default="exact", pattern="^(exact|month|hidden)$")

    @model_validator(mode="after")
    def ordered_window(self):
        if (
            self.start_day is not None
            and self.cutoff_day is not None
            and self.start_day > self.cutoff_day
        ):
            raise ValueError("observation start exceeds cutoff")
        return self


class PatientView(FrozenModel):
    subject_id: str
    consented: bool
    synthetic: bool
    policy: ExposurePolicy
    visits: tuple[Visit, ...]
    analytes: tuple[Analyte, ...]
    measurements: tuple[Measurement, ...]

    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


_PLAIN = re.compile(r"[\x20\x21\x23-\x5b\x5d-\x7e]*")


def opaque_id(salt: bytes, kind: str, *parts: str) -> str:
    if len(salt) < 16:
        raise ValueError("identifier salt must contain at least 16 bytes")
    items = (kind, *parts)
    if all(_PLAIN.fullmatch(item) for item in items):
        # Byte-identical to json.dumps(items, separators=(",", ":")) for printable ASCII
        # without quotes or backslashes, which covers all iPOP and synthetic identifiers.
        payload = ('["' + '","'.join(items) + '"]').encode()
    else:
        payload = json.dumps(list(items), separators=(",", ":")).encode()
    return f"{kind}_{hmac.digest(salt, payload, 'sha256').hex()[:24]}"


def make_view(record: PatientRecord, policy: ExposurePolicy, *, salt: bytes) -> PatientView:
    """No reference to the source record, salt, label store, or removed data survives."""
    analytes = tuple(
        sorted(
            (a for a in record.analytes if a.modality in policy.modalities and not a.qc_only),
            key=lambda a: a.id,
        )
    )
    allowed_analytes = {a.id for a in analytes}
    visible_visits = {
        v.id: v
        for v in record.visits
        if (policy.start_day is None or (v.day is not None and v.day >= policy.start_day))
        and (policy.cutoff_day is None or (v.day is not None and v.day <= policy.cutoff_day))
    }
    selected = [
        m
        for m in record.measurements
        if m.visit_id in visible_visits and m.analyte_id in allowed_analytes
    ]
    # A feature existing only in excluded visits must not reveal future availability.
    present_analytes = {m.analyte_id for m in selected}
    analytes = tuple(a for a in analytes if a.id in present_analytes)
    present = {m.visit_id for m in selected}
    visit_ids = {key: opaque_id(salt, "v", record.subject_id, key) for key in present}
    visits = []
    for key in sorted(present):
        visit = visible_visits[key]
        day = visit.day
        if policy.time_resolution == "hidden":
            day = None
        elif day is not None and policy.time_resolution == "month":
            day = (day // 30) * 30
        visits.append(Visit(id=visit_ids[key], day=day))
    measurements = tuple(
        sorted(
            (
                # Source measurements were validated at ingest; only IDs change here.
                # model_construct avoids re-validating ~10^6 objects on dense records.
                Measurement.model_construct(
                    id=opaque_id(salt, "m", record.subject_id, m.id),
                    visit_id=visit_ids[m.visit_id],
                    analyte_id=m.analyte_id,
                    value=m.value,
                    censor=m.censor,
                    replicate=m.replicate,
                )
                for m in selected
            ),
            key=lambda m: m.id,
        )
    )
    return PatientView(
        subject_id=opaque_id(salt, "p", record.subject_id),
        consented=record.consented,
        synthetic=record.synthetic,
        policy=policy,
        # Opaque-ID order carries no chronology. Source keys (iPOP sample IDs) sort
        # ~chronologically (90% of consecutive pairs, E14), so listing them in source
        # order would leak time order through a time-hidden view.
        visits=tuple(sorted(visits, key=lambda v: v.id)),
        analytes=analytes,
        measurements=measurements,
    )
