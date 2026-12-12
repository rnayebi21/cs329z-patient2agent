"""Typed deterministic comparisons. Execution receipts are local to one candidate."""

import hashlib
import json
from collections import defaultdict
from statistics import mean, median

from patient2agent.tasks.investigation import ComparisonRequest, InvestigationTask


def rows(task, feature=None):
    days = {v.id: v.day for v in task.observation.visits}
    contexts = {c.measurement_id: c for c in task.context}
    result = []
    for m in task.observation.measurements:
        if feature is not None and m.analyte_id != feature:
            continue
        c = contexts[m.id]
        result.append(
            dict(
                feature=m.analyte_id,
                day=days[m.visit_id],
                value=m.value,
                censor=m.censor,
                method=c.method,
                condition=c.condition,
            )
        )
    return result


def inventory(task, feature):
    selected = rows(task, feature)
    return {
        "feature": feature,
        "methods": sorted({r["method"] for r in selected}),
        "conditions": sorted({r["condition"] for r in selected}),
        "measurements": len(selected),
        "non_anchor_measurements": sum(r["day"] not in task.anchor_days for r in selected),
    }


def packet(task, features=None):
    selected = set(features or task.notes)
    return {
        "synthetic": True,
        "task_id": task.task_id,
        "question": (
            "For each requested feature, does the current period support an increase, "
            "decrease, stability or insufficient evidence relative to the reference and "
            "population of collections specified in its provenance note? Reconcile the "
            "three qualified conclusions; do not infer disease, treatment or causation."
        ),
        "features": [
            dict(
                id=a.id,
                modality=a.modality,
                name=a.name,
                unit=a.unit,
                note=task.notes[a.id],
                inventory=inventory(task, a.id),
            )
            for a in task.observation.analytes
            if a.id in selected
        ],
        "comparison_contract": {
            "early": [0, 29],
            "recent": [30, 59],
            "current": [60, 89],
            "paired_only": "restrict all periods to the provided anchor collection days",
            "anchor_days": task.anchor_days,
            "matching": "compare within each selected method/condition stratum",
            "estimator": (
                "exclude missing/censored values; median within day; require >=3 distinct "
                "days in both periods per stratum; current median minus reference median "
                "per eligible stratum; equal-weight mean across eligible strata"
            ),
            "direction": f"increase >= {task.threshold}, decrease <= -{task.threshold}; "
            "otherwise stable; null effect means insufficient",
            "units": "invented standardized units; gut is a synthetic composition coordinate",
        },
        "available_measurements": rows_for_features(task, selected),
    }


def rows_for_features(task, features):
    return [r for r in rows(task) if r["feature"] in features]


def compare(task: InvestigationTask, request: ComparisonRequest):
    if request.feature not in task.notes:
        raise ValueError("unknown feature")
    lo, hi = (0, 29) if request.reference == "early" else (30, 59)
    buckets = defaultdict(lambda: {"reference": defaultdict(list), "current": defaultdict(list)})
    for r in rows(task, request.feature):
        if r["value"] is None or r["censor"] is not None:
            continue
        if request.paired_only and r["day"] not in task.anchor_days:
            continue
        phase = "reference" if lo <= r["day"] <= hi else "current" if 60 <= r["day"] <= 89 else None
        if phase is None:
            continue
        key = (
            r["method"] if request.match_method else "*",
            r["condition"] if request.match_condition else "*",
        )
        buckets[key][phase][r["day"]].append(r["value"])
    groups = []
    effects = []
    for key, phases in sorted(buckets.items()):
        counts = {phase: len(values) for phase, values in phases.items()}
        usable = min(counts.values()) >= 3
        medians = {
            phase: median([median(v) for v in values.values()]) if values else None
            for phase, values in phases.items()
        }
        effect = medians["current"] - medians["reference"] if usable else None
        if effect is not None:
            effects.append(effect)
        groups.append(
            dict(method=key[0], condition=key[1], days=counts, medians=medians, effect=effect)
        )
    receipt = hashlib.sha256((task.task_id + request.model_dump_json()).encode()).hexdigest()[:24]
    return {
        "receipt": "analysis_" + receipt,
        "request": request.model_dump(),
        "eligible_strata": len(effects),
        "effect": mean(effects) if effects else None,
        "strata": groups,
    }


class AnalysisSession:
    def __init__(self, task, allowance=4):
        self.task, self.allowance = task, allowance
        self.calls = 0
        self.receipts = {}

    def execute(self, request, allowed_features=None):
        if self.calls >= self.allowance:
            raise ValueError("analysis allowance exhausted")
        self.calls += 1
        if allowed_features is not None and request.feature not in allowed_features:
            return {"error": "feature outside role scope"}
        if request.feature not in self.task.notes:
            return {"error": "unknown feature"}
        result = compare(self.task, request)
        self.receipts[result["receipt"]] = result
        return result

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.receipts, sort_keys=True).encode()).hexdigest()
