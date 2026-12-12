"""One invented E46 investigation case, end to end (submission-only wrapper).

This module adds no agent logic. It calls the copied research code:

* ``synthetic.investigation.make_case``: the frozen E46 case generator;
* ``agent.investigation.run_investigation``: the workflow, through the OpenAI Agents SDK;
* ``tools.investigation``: deterministic comparisons that issue evidence receipts;
* ``evaluation.investigation.freeze_reference`` / ``score``: the independent Decimal
  reference and the receipt-aware scorer, which never reach the candidate.

The default model is the existing scripted fixture ``InvestigationScriptedModel``. It
checks the integration offline; it is not LLM reasoning or a performance rerun. With
``--live``, the same case and scorer run on an explicitly named OpenRouter model through
the existing ``agent.provider.openrouter`` adapter, with explicit dollar and time caps.
"""

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import textwrap
import time

from patient2agent.agent.config import ProviderConfig, RunBudget, TokenPrices
from patient2agent.agent.investigation import ARMS, run_investigation
from patient2agent.agent.investigation_offline import InvestigationScriptedModel
from patient2agent.evaluation.investigation import freeze_reference, score
from patient2agent.synthetic.investigation import make_case
from patient2agent.tools.investigation import packet

EXIT_PASS, EXIT_FAIL, EXIT_USAGE = 0, 1, 2

# Fixed before the example was first run; see provenance/selection.json.
SEED = 20261211  # E46 frozen seed (experiments/e46_adaptive_investigation/config.json)
CASE_INDEX = 8  # first "interacting" case; RESULTS.md "Worked invented example"

# Hashes of the frozen E46 artifacts for this case, taken from the research checkout.
# Only hashes are stored: the hidden reference is recomputed, never shipped or printed
# as though it were computed here. Canonical form: see ``canonical_sha256``.
FROZEN_E46 = {
    "task_id": "case_8c241ec3b3b03c35",
    "family": "interacting",
    "task_sha256": "3bb41fd568d959216d3eac0dcccf655519fee6d7449ea42e0f036582f3f7d607",
    "reference_sha256": "f077607e16193314ca8e0b0b4f4d13bb1d7ea23afb48883a3a5a05789445f45b",
    "synthetic_cases_json_sha256": (
        "619db71033b0bb5d382cda15bd3d9085807c28f1d43c9c4ef07e2bcd817ee4f2"
    ),
    "references_json_sha256": "2b29fc942b8412129beb4704958e9bcf37992c767bec6fbddee5363cf1b5095e",
}

# E46 frozen per-run candidate budget and maximum token prices (config.json).
E46_BUDGET = {
    "max_model_calls": 6,
    "max_tool_calls": 48,
    "max_total_tokens": 250000,
    "max_output_tokens": 16384,
    "max_input_bytes": 200000,
    "max_seconds": 900,
    "max_spend_usd": 2.1,
}
E46_MAX_TOKEN_PRICES = {"input_usd": 0.000004, "output_usd": 0.000015}
E46_REASONING_EFFORT = "high"
HOSTED_MAX_DOLLARS = E46_BUDGET["max_spend_usd"]  # cannot exceed the paper's per-run cap
HOSTED_MAX_SECONDS = float(E46_BUDGET["max_seconds"])
FABRICATED_RECEIPT = "analysis_" + "0" * 24
WIDTH = 100


class UsageError(Exception):
    """Invalid invocation or configuration; nothing was run."""


class PreflightError(Exception):
    """Hosted setup failed before any model call."""


def canonical_sha256(value) -> str:
    text = json.dumps(
        json.loads(json.dumps(value, allow_nan=False)),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_case():
    case = make_case(CASE_INDEX, SEED)
    checks = {
        "task_id": case.task.task_id == FROZEN_E46["task_id"],
        "family": case.family == FROZEN_E46["family"],
        "task_sha256": canonical_sha256(case.task.model_dump(mode="json"))
        == FROZEN_E46["task_sha256"],
    }
    return case, checks


def build_reference(case):
    """Independent Decimal reference; kept here, never passed to the workflow."""
    reference = freeze_reference(case.task, case.required)
    return reference, canonical_sha256(reference) == FROZEN_E46["reference_sha256"]


def negative_controls(task, answer, reference, receipts):
    """Deliberately invalid variants of one supported finding, scored by the same scorer."""
    if answer is None:
        return []
    baseline = score(task, answer, reference, receipts)["features"]
    index = next(
        (i for i, f in enumerate(answer.findings) if baseline.get(f.feature, {}).get("supported")),
        None,
    )
    if index is None:
        return []
    finding = answer.findings[index]
    variants = (
        ("fabricated evidence id", finding.model_copy(update={"evidence_ref": FABRICATED_RECEIPT})),
        (
            "reported effect altered by +1.0",
            finding.model_copy(update={"effect": (finding.effect or 0.0) + 1.0}),
        ),
    )
    results = []
    for label, changed in variants:
        findings = list(answer.findings)
        findings[index] = changed
        mutated = answer.model_copy(update={"findings": tuple(findings)})
        outcome = score(task, mutated, reference, receipts)
        results.append(
            {
                "control": label,
                "feature": finding.feature,
                "accepted": bool(outcome["features"][finding.feature]["supported"]),
            }
        )
    return results


async def run_case(arm, *, model, budget, prices, model_settings=None):
    started = time.perf_counter()
    case, case_checks = build_case()
    reference, reference_matches = build_reference(case)
    run = await run_investigation(
        case.task,
        mode=arm,
        model=model,
        budget=budget,
        prices=prices,
        model_settings=model_settings,
    )
    assessment = score(case.task, run.answer, reference, run.receipts)
    controls = negative_controls(case.task, run.answer, reference, run.receipts)
    elapsed = time.perf_counter() - started
    return case, reference, run, assessment, controls, case_checks, reference_matches, elapsed


def summarize(arm, mode, model_label, outcome, hosted=None):
    case, reference, run, assessment, controls, case_checks, reference_matches, elapsed = outcome
    public = packet(case.task)
    features = {f["id"]: f for f in public["features"]}
    verification = {}
    for feature, target in reference.items():
        verification[feature] = dict(
            assessment["features"][feature],
            reference_direction=target["direction"],
            reference_effect=target["effect"],
        )
    frozen_ok = all(case_checks.values()) and reference_matches
    controls_ok = bool(controls) and not any(c["accepted"] for c in controls)
    supported = assessment["counts"].get("supported", 0)
    passed = frozen_ok and run.status == "complete" and assessment["complete_case"] and controls_ok
    metrics = run.metrics
    result = {
        "example": "Patient2Agent investigation comparison (E46): one-case reproducibility check",
        "data": "invented (synthetic E46 case; not a patient record)",
        "mode": mode,
        "model": model_label,
        "workflow": arm,
        "case": {
            "seed": SEED,
            "case_index": CASE_INDEX,
            "task_id": case.task.task_id,
            "family": case.family,
        },
        "question": public["question"],
        "features": [
            {"id": f["id"], "modality": f["modality"], "note": f["note"]} for f in features.values()
        ],
        "analyses": [
            {
                "receipt": r["receipt"],
                "request": r["request"],
                "eligible_strata": r["eligible_strata"],
                "effect": r["effect"],
            }
            for r in run.receipts.values()
        ],
        "answer": run.answer.model_dump(mode="json") if run.answer is not None else None,
        "verification": {
            "frozen_e46_case_regenerated": all(case_checks.values()),
            "frozen_e46_reference_reproduced": reference_matches,
            "execution_status": run.status,
            "stages": run.stages,
            "features": verification,
            "supported": supported,
            "planned": len(reference),
            "negative_controls": controls,
        },
        "calls": {
            "model_calls": metrics.get("model_calls"),
            "analysis_calls": metrics.get("analysis_calls"),
            "analysis_allowance": 48 if arm == "exhaustive" else 4,
        },
        "elapsed_seconds": round(elapsed, 3),
        "passed": bool(passed),
    }
    if hosted is not None:
        result["hosted"] = hosted | {
            "provider_reported_input_tokens": metrics.get("input_tokens"),
            "provider_reported_output_tokens": metrics.get("output_tokens"),
            "provider_billed_cost_usd": metrics.get("billed_cost_usd"),
            "harness_cost_bound_usd": metrics.get("budgeted_cost_usd"),
        }
    return result


def _count(n, noun):
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _flag(value):
    return "yes" if value else "no"


def _wrap(text, indent):
    return textwrap.fill(text, width=WIDTH, initial_indent=indent, subsequent_indent=indent + "  ")


def _effect(value):
    return "  null" if value is None else f"{value:+.3f}"


def render(result) -> str:
    lines = [result["example"], "=" * len(result["example"])]
    case = result["case"]
    lines += [
        f"Data:     INVENTED E46 case {case['task_id']} (index {case['case_index']}, seed "
        f"{case['seed']},",
        f"          family '{case['family']}'). Not a patient record.",
    ]
    if result["mode"] == "scripted":
        lines += [
            "Model:    SCRIPTED offline fixture (InvestigationScriptedModel) through the OpenAI",
            "          Agents SDK. This is an integration check of the SDK, tool, receipt and",
            "          scorer path, not LLM reasoning or a performance rerun. No provider client",
            "          is constructed and no API key is read.",
        ]
    else:
        hosted = result["hosted"]
        lines += [
            f"Model:    HOSTED {result['model']} via OpenRouter (Agents SDK, Responses API),",
            f"          reasoning effort {hosted['reasoning_effort']}, caps "
            f"${hosted['max_dollars']:.2f} and {hosted['max_seconds']:.0f} s. One attempt, no",
            "          retries, no fallback. Output can differ between hosted runs.",
        ]
    lines.append(f"Workflow: {result['workflow']}")
    lines += ["", "Question", _wrap(result["question"], "  ")]
    lines += ["", "Provenance notes (public; they define the requested comparison)"]
    for feature in result["features"]:
        lines.append(_wrap(f"{feature['id']} ({feature['modality']}): {feature['note']}", "  "))
    lines += ["", "Comparisons executed (typed request -> deterministic receipt)"]
    if not result["analyses"]:
        lines.append("  none")
    for i, analysis in enumerate(result["analyses"], 1):
        r = analysis["request"]
        lines.append(
            f"  {i}. {r['feature']}  reference {r['reference']:<6} | match method "
            f"{_flag(r['match_method']):<3} | match condition {_flag(r['match_condition']):<3} "
            f"| anchor days only {_flag(r['paired_only'])}"
        )
        lines.append(f"     -> effect {_effect(analysis['effect'])}, receipt {analysis['receipt']}")
    lines += ["", "Answer (writer output)"]
    if result["answer"] is None:
        lines.append("  none returned")
    else:
        for f in result["answer"]["findings"]:
            evidence = f["evidence_ref"] or "(none)"
            lines.append(
                f"  {f['feature']}  {f['direction']:<12} effect {_effect(f['effect'])}  "
                f"evidence {evidence}"
            )
    v = result["verification"]
    lines += ["", "Independent verification (Decimal reference + receipt-aware scorer)"]
    lines.append(
        "  Frozen E46 case regenerated: "
        + ("yes" if v["frozen_e46_case_regenerated"] else "NO")
        + "; frozen E46 reference reproduced: "
        + ("yes" if v["frozen_e46_reference_reproduced"] else "NO")
    )
    row = "  {:<11}  {:<13}  {:<20}  {:<8}  {:<9}  {}"
    lines.append(row.format("feature", "result", "cited receipt uses", "effect", "direction", ""))
    lines.append(row.format("", "", "requested comparison", "verified", "correct", "reference"))
    for feature, d in sorted(v["features"].items()):
        status = "SUPPORTED" if d.get("supported") else "NOT SUPPORTED"
        reference = f"{d['reference_direction']} {_effect(d['reference_effect']).strip()}"
        if d.get("missing_or_duplicate"):
            lines.append(f"  {feature}  {status:<13}  finding missing or duplicated   {reference}")
            continue
        lines.append(
            row.format(
                feature,
                status,
                _flag(d["target_estimand_agreement"]),
                _flag(d["numerically_consistent"]),
                _flag(d["direction_correct"]),
                reference,
            )
        )
    stages = ", ".join(f"{k}={s}" for k, s in v["stages"].items())
    lines.append(
        _wrap(
            f"Supported conclusions: {v['supported']}/{v['planned']}; "
            f"execution {v['execution_status']} ({stages})",
            "  ",
        )
    )
    if v["negative_controls"]:
        controls = "; ".join(
            f"{c['control']} -> {'ACCEPTED (scorer defect)' if c['accepted'] else 'rejected'}"
            for c in v["negative_controls"]
        )
        lines.append(
            _wrap(f"Negative controls on {v['negative_controls'][0]['feature']}: {controls}", "  ")
        )
    else:
        lines.append("  Negative controls: not run (no supported finding to perturb)")
    calls = result["calls"]
    lines += [
        "",
        _wrap(
            f"Calls: {_count(calls['model_calls'], 'model call')}, "
            f"{_count(calls['analysis_calls'], 'comparison execution')} "
            f"(allowance {calls['analysis_allowance']}). "
            f"Example time: {result['elapsed_seconds']:.2f} s (excludes Python start-up).",
            "",
        ),
    ]
    if result["mode"] == "hosted":
        h = result["hosted"]
        billed = h["provider_billed_cost_usd"]
        lines.append(
            f"Provider-reported usage: {h['provider_reported_input_tokens']} input and "
            f"{h['provider_reported_output_tokens']} output tokens; billed "
            + ("unavailable" if billed is None else f"${billed:.6f}")
            + ". Provider account records remain the billing authority."
        )
    lines.append(
        "RESULT: PASS (exit 0)"
        if result["passed"]
        else "RESULT: FAIL (exit 1). Verification did not pass; see the lines above."
    )
    return "\n".join(line.rstrip() for line in lines)


def _positive_cap(name, value, upper):
    if value is None:
        raise UsageError(f"--live requires an explicit {name}")
    if not math.isfinite(value) or value <= 0 or value > upper:
        raise UsageError(f"{name} must be finite, greater than 0 and at most {upper:g}")
    return value


def parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="p2a-example",
        description=(
            "Run the fixed invented E46 case (index 8) through the Patient2Agent "
            "investigation workflow and verify the answer with the independent scorer. "
            "Default: scripted offline model, no API key, no network."
        ),
    )
    parser.add_argument(
        "--arm",
        choices=ARMS,
        default="single",
        help="workflow to run (default: single investigator)",
    )
    parser.add_argument("--json", action="store_true", help="print the result as JSON")
    hosted = parser.add_argument_group("optional hosted mode (spends money)")
    hosted.add_argument("--live", action="store_true", help="use a hosted OpenRouter model")
    hosted.add_argument("--model", help="explicit OpenRouter model ID, e.g. openai/<model>")
    hosted.add_argument(
        "--max-dollars", type=float, help=f"per-run spend cap in USD (<= {HOSTED_MAX_DOLLARS})"
    )
    hosted.add_argument(
        "--max-seconds", type=float, help=f"per-run wall-clock cap (<= {HOSTED_MAX_SECONDS:g})"
    )
    hosted.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "omit"),
        help=f"default {E46_REASONING_EFFORT} (the E46 setting); 'omit' sends none",
    )
    args = parser.parse_args(argv)
    hosted_only = {
        "--model": args.model,
        "--max-dollars": args.max_dollars,
        "--max-seconds": args.max_seconds,
        "--reasoning-effort": args.reasoning_effort,
    }
    if not args.live:
        given = [flag for flag, value in hosted_only.items() if value is not None]
        if given:
            verb = "requires" if len(given) == 1 else "require"
            raise UsageError(f"{', '.join(given)} {verb} --live; the default run is scripted")
        return args
    if not args.model or not args.model.strip():
        raise UsageError("--live requires an explicit --model; no default model is chosen")
    args.max_dollars = _positive_cap("--max-dollars", args.max_dollars, HOSTED_MAX_DOLLARS)
    args.max_seconds = _positive_cap("--max-seconds", args.max_seconds, HOSTED_MAX_SECONDS)
    if args.reasoning_effort is None:
        args.reasoning_effort = E46_REASONING_EFFORT
    return args


async def scripted(args):
    outcome = await run_case(
        args.arm,
        model=InvestigationScriptedModel(),
        budget=RunBudget(**E46_BUDGET),
        prices=TokenPrices(**E46_MAX_TOKEN_PRICES),
    )
    return summarize(
        args.arm, "scripted", "InvestigationScriptedModel (scripted offline fixture)", outcome
    )


async def hosted(args):
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise UsageError(
            "OPENROUTER_API_KEY is not set, so hosted mode was not started. "
            "Nothing was run; there is no fallback to the scripted model."
        )
    # Imported only here: the default scripted path never loads the provider adapter.
    from patient2agent.agent.provider import openrouter

    effort = None if args.reasoning_effort == "omit" else args.reasoning_effort
    config = ProviderConfig(
        model=args.model.strip(), reasoning_effort=effort, request_timeout=args.max_seconds
    )
    try:
        # Reads the public model catalogue; refuses unknown IDs or missing capabilities.
        provider = await asyncio.to_thread(openrouter, config, api_key=key)
    except ValueError as error:
        raise UsageError(f"hosted preflight refused: {error}") from None
    except OSError as error:
        raise PreflightError(
            f"hosted preflight failed: the public OpenRouter model catalogue could not be "
            f"read ({type(error).__name__}); no model call was made"
        ) from None
    try:
        budget = RunBudget(
            **(E46_BUDGET | {"max_spend_usd": args.max_dollars, "max_seconds": args.max_seconds})
        )
        outcome = await run_case(
            args.arm,
            model=provider.model,
            budget=budget,
            prices=provider.prices,
            model_settings=provider.settings,
        )
    finally:
        await provider.close()
    details = {
        "provider": "OpenRouter",
        "reasoning_effort": args.reasoning_effort,
        "max_dollars": args.max_dollars,
        "max_seconds": args.max_seconds,
        "catalogue_prices_usd_per_token": provider.prices.model_dump(),
    }
    return summarize(args.arm, "hosted", config.model, outcome, hosted=details)


def main(argv=None) -> int:
    try:
        args = parse_args(sys.argv[1:] if argv is None else argv)
        result = asyncio.run(hosted(args) if args.live else scripted(args))
    except UsageError as error:
        print(f"p2a-example: error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except SystemExit as exit_:  # argparse
        return exit_.code if isinstance(exit_.code, int) else EXIT_USAGE
    except PreflightError as error:
        print(f"p2a-example: error: {error}", file=sys.stderr)
        return EXIT_FAIL
    print(json.dumps(result, indent=2) if args.json else render(result))
    return EXIT_PASS if result["passed"] else EXIT_FAIL


if __name__ == "__main__":
    sys.exit(main())
