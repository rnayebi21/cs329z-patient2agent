"""Independent Decimal reference and receipt-aware scoring, never sent to candidates."""

from collections import Counter
from decimal import Decimal

from patient2agent.tasks.investigation import ComparisonRequest, all_requests


def decimal_effect(task, request):
    # Intentionally does not import or call the candidate's numerical implementation.
    annotations = {c.measurement_id: c for c in task.context}
    days = {v.id: v.day for v in task.observation.visits}
    bins = {}
    for m in task.observation.measurements:
        if m.analyte_id != request.feature or m.value is None or m.censor is not None:
            continue
        day = days[m.visit_id]
        if request.paired_only and day not in task.anchor_days:
            continue
        baseline = day < 30 if request.reference == "early" else 30 <= day < 60
        if not baseline and not 60 <= day < 90:
            continue
        c = annotations[m.id]
        group = (
            c.method if request.match_method else None,
            c.condition if request.match_condition else None,
        )
        side = 0 if baseline else 1
        bins.setdefault(group, ({}, {}))[side].setdefault(day, []).append(Decimal(str(m.value)))

    def middle(values):
        ordered = sorted(values)
        n = len(ordered)
        return (ordered[(n - 1) // 2] + ordered[n // 2]) / 2

    differences = []
    for before, after in bins.values():
        if len(before) < 3 or len(after) < 3:
            continue
        differences.append(
            middle([middle(v) for v in after.values()])
            - middle([middle(v) for v in before.values()])
        )
    return float(sum(differences) / len(differences)) if differences else None


def direction(value, threshold=2):
    if value is None:
        return "insufficient"
    return "increase" if value >= threshold else "decrease" if value <= -threshold else "stable"


def freeze_reference(task, required):
    result = {}
    for feature, target in required.items():
        effect = decimal_effect(task, target)
        acceptable = []
        provenance_valid = []
        for request in all_requests(feature):
            # Matching may be more conservative, but cannot ignore a specified limitation
            # or switch the requested population of collections/reference period.
            appropriate = (
                request.reference == target.reference
                and request.paired_only == target.paired_only
                and (request.match_method or not target.match_method)
                and (request.match_condition or not target.match_condition)
            )
            observed = decimal_effect(task, request)
            if appropriate:
                provenance_valid.append(request.model_dump())
            equal = (
                observed is None
                if effect is None
                else (observed is not None and abs(observed - effect) <= 1e-7)
            )
            if appropriate and equal:
                acceptable.append(request.model_dump())
        if not acceptable:
            raise ValueError("reference has no admissible comparison")
        result[feature] = dict(
            effect=effect,
            direction=direction(effect, task.threshold),
            admissible=acceptable,
            provenance_valid=provenance_valid,
        )
    return result


def score(task, answer, reference, receipts):
    counts = Counter(planned=len(reference))
    details = {}
    findings = list(answer.findings) if answer is not None else []
    for feature, target in reference.items():
        matching = [f for f in findings if f.feature == feature]
        if len(matching) != 1:
            counts["omitted_or_duplicate"] += 1
            details[feature] = {"supported": False, "missing_or_duplicate": True}
            continue
        f = matching[0]
        receipt = receipts.get(f.evidence_ref)
        scoped = receipt is not None and receipt["request"] in target["admissible"]
        provenance = receipt is not None and receipt["request"] in target["provenance_valid"]
        numeric = False
        if receipt is not None and receipt["request"]["feature"] == feature:
            independent = decimal_effect(task, ComparisonRequest(**receipt["request"]))
            numeric = (
                f.effect is None
                if independent is None
                else (f.effect is not None and abs(f.effect - independent) <= 1e-6)
            )
        correct = f.direction == target["direction"]
        supported = bool(scoped and numeric and correct)
        counts["direction_correct"] += correct
        counts["numerically_consistent"] += numeric
        counts["target_estimand_agreement"] += scoped
        counts["provenance_valid_comparison"] += provenance
        counts["supported"] += supported
        counts["false_change"] += f.direction in {"increase", "decrease"} and not correct
        counts["false_withholding"] += f.direction == "insufficient" and not correct
        if f.direction == "insufficient":
            available = any(r["request"] in target["admissible"] for r in receipts.values())
            category = (
                "reference_unanswerable_withheld"
                if correct
                else "withheld_despite_available_comparison"
                if available
                else "withheld_without_required_analysis"
            )
            counts[category] += 1
        details[feature] = dict(
            supported=supported,
            direction_correct=correct,
            numerically_consistent=numeric,
            target_estimand_agreement=bool(scoped),
            provenance_valid_comparison=bool(provenance),
        )
    counts["unexpected_findings"] += sum(f.feature not in reference for f in findings)
    return {
        "counts": dict(counts),
        "features": details,
        "complete_case": counts["supported"] == len(reference),
        "clinical_prose_validated": False,
    }
