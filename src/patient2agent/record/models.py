"""Immutable in-memory records. Labels are deliberately stored separately."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Modality = Literal[
    "clinical", "cytokine", "proteome", "metabolome", "transcriptome", "gut", "nasal"
]
MODALITIES = ("clinical", "cytokine", "proteome", "metabolome", "transcriptome", "gut", "nasal")
Censor = Literal["<", ">"] | None


class FrozenModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Analyte(FrozenModel):
    id: str = Field(min_length=1, max_length=160)
    modality: Modality
    name: str = Field(min_length=1, max_length=240)
    unit: str | None = Field(default=None, max_length=60)
    scale: Literal["as_released", "log2", "clr"] = "as_released"
    qc_only: bool = False


class Visit(FrozenModel):
    id: str = Field(min_length=1)
    day: int | None = None


class Measurement(FrozenModel):
    id: str = Field(min_length=1)
    visit_id: str
    analyte_id: str
    value: float | None
    censor: Censor = None
    replicate: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def censor_has_limit(self) -> Self:
        if self.censor is not None and self.value is None:
            raise ValueError("a censored measurement must have a finite limit")
        return self


class PatientRecord(FrozenModel):
    subject_id: str = Field(min_length=1)
    consented: bool = False
    synthetic: bool = False
    visits: tuple[Visit, ...]
    analytes: tuple[Analyte, ...]
    measurements: tuple[Measurement, ...]
    source_hashes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def consistent_references(self) -> Self:
        for items in (self.visits, self.analytes, self.measurements):
            if len({item.id for item in items}) != len(items):
                raise ValueError("record identifiers must be unique within each entity type")
        visits = {v.id for v in self.visits}
        analytes = {a.id for a in self.analytes}
        if any(m.visit_id not in visits or m.analyte_id not in analytes for m in self.measurements):
            raise ValueError("measurement refers to an unknown visit or analyte")
        return self


class VisitLabel(FrozenModel):
    subject_id: str
    visit_id: str
    category: str
    phase: str | None = None
    note_present: bool = False


class LabelStore(FrozenModel):
    labels: tuple[VisitLabel, ...] = ()
    ambiguous_visits: tuple[tuple[str, str], ...] = ()


class Cohort(FrozenModel):
    records: tuple[PatientRecord, ...]
    labels: LabelStore

    @model_validator(mode="after")
    def unique_subjects(self) -> Self:
        if len({r.subject_id for r in self.records}) != len(self.records):
            raise ValueError("subject identifiers must be unique")
        return self
