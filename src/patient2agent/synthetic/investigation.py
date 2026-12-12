"""Invented comparison-selection cases. Not simulations of clinical disease."""

import hashlib
import random
from dataclasses import dataclass

from patient2agent.record.models import Analyte, Measurement, PatientRecord, Visit
from patient2agent.tasks.investigation import ComparisonRequest, InvestigationTask, SampleContext
from patient2agent.views.patient import ExposurePolicy, make_view, opaque_id


@dataclass(frozen=True)
class SyntheticCase:
    task: InvestigationTask
    required: dict[str, ComparisonRequest]
    family: str


def make_suite(seed=20261211):
    return tuple(make_case(i, seed) for i in range(16))


def make_case(index, seed=20261211):
    rng = random.Random(seed + index * 919)
    family = ("control", "one_limitation", "interacting", "insufficient")[index // 4]
    subject = hashlib.sha256(f"invented:{seed}:{index}".encode()).hexdigest()[:16]
    salt = hashlib.sha256(f"synthetic-salt:{seed}".encode()).digest()
    features = [f"feature_{s}" for s in rng.sample(range(100, 999), 3)]
    modalities = ("clinical", "metabolome", "gut")
    effects = [-6.0, 0.0, 6.0]
    rng.shuffle(effects)
    visits = [Visit(id=f"day{d}", day=d) for d in range(90)] + [Visit(id="later", day=120)]
    anchors = tuple(d for start in (0, 30, 60) for d in range(start, start + 18))
    analytes, measurements, contexts, notes, required = [], [], [], {}, {}
    for j, feature in enumerate(features):
        hard = family in {"interacting", "insufficient"}
        method = hard or (family == "one_limitation" and j == index % 3)
        condition = hard and (index + j) % 3 != 0
        paired = hard and (index + j) % 2 == 0
        recent = hard and (index + j) % 3 != 1
        target = ComparisonRequest(
            feature=feature,
            reference="recent" if recent else "early",
            match_method=method,
            match_condition=condition,
            paired_only=paired,
        )
        required[feature] = target
        method_names = rng.sample(["A17", "R42", "V06", "K93"], 3)
        condition_names = rng.sample(["Cedar", "Elm", "Birch", "Pine"], 2)
        reference_note = (
            "The earlier period precedes the documented regimen change. The requested "
            "comparison is against the subsequent settled period, days 30–59."
            if recent
            else "The requested reference is the original period, days 0–29; the intervening "
            "period is a transient excursion and is not the reference for this question."
        )
        method_note = (
            "Processing versions have unbridged additive offsets. Only changes within "
            "the same version are interpretable; average the estimable version-specific changes."
            if method
            else (
                "The processing identifiers are administrative aliases "
                "of the same validated method."
            )
        )
        condition_note = (
            "Collection conditions have distinct levels and their mix changes over time. "
            "The target is the equally weighted within-condition change, not the changing mix."
            if condition
            else "Collection labels distinguish interchangeable logistics groups; no condition "
            "adjustment is required."
        )
        alignment_note = (
            "This question concerns the joint collection schedule. Use the anchor days only; "
            "additional collections answer a different question."
            if paired
            else (
                "This question concerns all collections for this feature, "
                "including non-anchor days."
            )
        )
        notes[feature] = " ".join((reference_note, method_note, condition_note, alignment_note))
        analytes.append(
            Analyte(
                id=feature,
                modality=modalities[j],
                name="Invented " + modalities[j] + " coordinate",
                unit="synthetic standardized units",
            )
        )
        for phase, start in enumerate((0, 30, 60)):
            # All four method/condition cells are represented in each anchor period,
            # but their weights differ; unmatched pooling can reverse a trajectory.
            cells = (
                ([0] * 9 + [1] * 3 + [2] * 3 + [3] * 3)
                if phase < 2
                else ([0] * 3 + [1] * 3 + [2] * 3 + [3] * 9)
            )
            rng.shuffle(cells)
            for n in range(24):
                day = start + (n if n < 18 else n + 6)
                cell = cells[n] if n < 18 else (0 if phase < 2 else 3)
                version, context = divmod(cell, 2)
                method_name = method_names[version]
                if family == "insufficient" and j == index % 3 and phase == 2:
                    method_name = method_names[2]  # no bridge or matching baseline
                baseline_shift = (10.0 if recent else -9.0) if phase == 1 else 0.0
                # Current is generated relative to the reference explicitly requested.
                current = (10.0 if recent else 0.0) + effects[j] if phase == 2 else baseline_shift
                value = 40 + current + (18 * version if method else 0)
                value += 12 * context if condition else 0
                if n >= 18 and paired:
                    value += -30 if phase == 2 else 30
                # Symmetric tiny measurement noise; oracle uses the realized values.
                value += rng.choice([-0.2, 0.0, 0.2])
                missing = family == "insufficient" and j == (index + 1) % 3 and phase == 2
                mid = f"m{j}-{phase}-{n}"
                measurements.append(
                    Measurement(
                        id=mid,
                        visit_id=f"day{day}",
                        analyte_id=feature,
                        value=None if missing else round(value, 3),
                    )
                )
                contexts.append(
                    SampleContext(
                        measurement_id=opaque_id(salt, "m", subject, mid),
                        method=method_name,
                        condition=condition_names[context],
                        known_day=day,
                    )
                )
        measurements.append(
            Measurement(id=f"future{j}", visit_id="later", analyte_id=feature, value=987654321.0)
        )
    record = PatientRecord(
        subject_id=subject,
        consented=True,
        synthetic=True,
        visits=tuple(visits),
        analytes=tuple(analytes),
        measurements=tuple(measurements),
    )
    view = make_view(record, ExposurePolicy(start_day=0, cutoff_day=89), salt=salt)
    task = InvestigationTask(
        task_id="case_" + subject,
        observation=view,
        context=tuple(contexts),
        notes=notes,
        anchor_days=anchors,
    )
    return SyntheticCase(task=task, required=required, family=family)
