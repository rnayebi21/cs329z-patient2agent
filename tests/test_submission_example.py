"""Submission-only checks for the single-case E46 example (offline; network is blocked).

The hosted adapter is exercised through the real ``openrouter`` adapter, Agents SDK and
OpenAI client with a mocked catalogue and mocked HTTP transport. No request leaves
the process; see tests/conftest.py.
"""

import json
from pathlib import Path

import httpx2
import pytest
from openai import AsyncOpenAI

import patient2agent
import patient2agent.agent.provider as provider_module
import patient2agent.submission.example as example
from patient2agent.agent.compact import expand
from patient2agent.agent.investigation_offline import InvestigationScriptedModel, read_public_note
from patient2agent.agent.multimodal_offline import public_request

# Receipts the deterministic comparison tool issues for this case's requested
# comparisons. They equal the receipts cited by the frozen hosted E46
# single-investigator record for case_8c241ec3b3b03c35 (receipt = hash of task + request).
EXPECTED = {
    "feature_498": ("stable", 0.0, "analysis_491ddf877c4583cec3d38c47"),
    "feature_811": ("increase", 6.1, "analysis_c62a6826b15db29815ec408e"),
    "feature_897": ("decrease", -5.95, "analysis_bd40ed86427aadc49b798070"),
}
FAKE_KEY = "sk-or-v1-synthetic-test-key-never-print"
MOCK_MODEL = "openai/mock-model-for-tests"


def _only_local_trace_processor():
    # Pinned SDK 0.24.0 internals: the network exporter must have been replaced.
    from agents.tracing import get_trace_provider

    from patient2agent.agent.tracing import ROUTER

    return get_trace_provider()._multi_processor._processors == (ROUTER,)


def _keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def run_cli(capsys, *argv):
    code = example.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_package_resolves_inside_this_checkout():
    root = Path(__file__).resolve().parents[1]
    assert Path(patient2agent.__file__).resolve().is_relative_to(root / "src")


def test_default_example_passes_and_repeats_deterministically(capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    outputs = []
    for _ in range(2):
        code, out, err = run_cli(capsys, "--json")
        assert code == 0, err
        result = json.loads(out)
        result.pop("elapsed_seconds")
        outputs.append(result)
    assert outputs[0] == outputs[1]
    result = outputs[0]
    assert result["mode"] == "scripted" and result["passed"] is True
    assert result["case"]["task_id"] == "case_8c241ec3b3b03c35"
    v = result["verification"]
    assert v["frozen_e46_case_regenerated"] and v["frozen_e46_reference_reproduced"]
    assert (v["supported"], v["planned"], v["execution_status"]) == (3, 3, "complete")
    assert [c["accepted"] for c in v["negative_controls"]] == [False, False]
    findings = {f["feature"]: f for f in result["answer"]["findings"]}
    for feature, (direction, effect, receipt) in EXPECTED.items():
        assert findings[feature]["direction"] == direction
        assert findings[feature]["effect"] == pytest.approx(effect, abs=1e-9)
        assert findings[feature]["evidence_ref"] == receipt
    assert sorted(a["receipt"] for a in result["analyses"]) == sorted(
        receipt for _, _, receipt in EXPECTED.values()
    )
    assert result["calls"] == {"model_calls": 3, "analysis_calls": 3, "analysis_allowance": 4}


def test_text_output_labels_invented_data_and_scripted_model(capsys):
    code, out, _ = run_cli(capsys)
    assert code == 0
    assert "INVENTED" in out and "SCRIPTED offline fixture" in out
    assert "Supported conclusions: 3/3" in out
    assert out.rstrip().endswith("RESULT: PASS (exit 0)")


def test_default_run_never_builds_a_provider_even_with_a_key(capsys, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)

    def forbidden(*args, **kwargs):
        raise AssertionError("the scripted example must not construct a provider")

    monkeypatch.setattr(provider_module, "openrouter", forbidden)
    monkeypatch.setattr(provider_module, "AsyncOpenAI", forbidden)
    code, out, _ = run_cli(capsys)
    assert code == 0 and "SCRIPTED" in out and FAKE_KEY not in out
    assert _only_local_trace_processor()


def test_candidate_requests_never_contain_the_hidden_reference(capsys, monkeypatch):
    seen = []

    class Capture(InvestigationScriptedModel):
        async def get_response(self, *args, **kwargs):
            seen.append(expand(public_request(kwargs.get("input", args[1]))))
            return await super().get_response(*args, **kwargs)

    monkeypatch.setattr(example, "InvestigationScriptedModel", Capture)
    code, _, _ = run_cli(capsys)
    assert code == 0 and len(seen) == 3
    for request in seen:
        assert not {"admissible", "provenance_valid", "family", "required"} & set(_keys(request))
        assert "987654321" not in json.dumps(request)  # post-cutoff canary stays hidden


def test_pooled_baseline_is_rejected_by_the_scorer_and_exits_nonzero(capsys):
    code, out, _ = run_cli(capsys, "--arm", "fixed", "--json")
    result = json.loads(out)
    assert code == 1 and result["passed"] is False
    assert result["verification"]["supported"] == 0
    assert all(not a["request"]["match_method"] for a in result["analyses"])


def test_negative_controls_reject_fabricated_and_altered_evidence():
    case, _ = example.build_case()
    reference, matches = example.build_reference(case)
    assert matches
    from patient2agent.tasks.investigation import Finding, InvestigationAnswer
    from patient2agent.tools.investigation import compare

    receipts, findings = {}, []
    for feature, request in case.required.items():
        receipt = compare(case.task, request)
        receipts[receipt["receipt"]] = receipt
        findings.append(
            Finding(
                feature=feature,
                direction=reference[feature]["direction"],
                effect=receipt["effect"],
                evidence_ref=receipt["receipt"],
                qualification="Invented test answer.",
            )
        )
    answer = InvestigationAnswer(findings=tuple(findings), synthesis="Invented", limitations=())
    controls = example.negative_controls(case.task, answer, reference, receipts)
    assert [c["control"] for c in controls] == [
        "fabricated evidence id",
        "reported effect altered by +1.0",
    ]
    assert not any(c["accepted"] for c in controls)


LIVE = ("--live", "--model", MOCK_MODEL)


@pytest.mark.parametrize(
    "argv,message",
    [
        (["--model", MOCK_MODEL], "--model requires --live"),
        (["--max-dollars", "0.5"], "--max-dollars requires --live"),
        (["--live", "--max-dollars", "0.5", "--max-seconds", "60"], "explicit --model"),
        ([*LIVE, "--max-seconds", "60"], "explicit --max-dollars"),
        ([*LIVE, "--max-dollars", "0.5"], "explicit --max-seconds"),
        ([*LIVE, "--max-dollars", "nan", "--max-seconds", "60"], "finite"),
        ([*LIVE, "--max-dollars", "inf", "--max-seconds", "60"], "finite"),
        ([*LIVE, "--max-dollars", "-1", "--max-seconds", "60"], "finite"),
        ([*LIVE, "--max-dollars", "2.5", "--max-seconds", "60"], "2.1"),
        ([*LIVE, "--max-dollars", "0.5", "--max-seconds", "901"], "900"),
    ],
)
def test_hosted_mode_requires_explicit_model_and_finite_limits(capsys, monkeypatch, argv, message):
    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    code, out, err = run_cli(capsys, *argv)
    assert code == 2 and message in err and out == ""


def test_missing_key_stops_without_switching_mode(capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    def forbidden(*args, **kwargs):
        raise AssertionError("no scripted fallback is allowed")

    monkeypatch.setattr(example, "InvestigationScriptedModel", forbidden)
    monkeypatch.setattr(provider_module, "available_models", forbidden)
    code, out, err = run_cli(
        capsys, "--live", "--model", MOCK_MODEL, "--max-dollars", "0.5", "--max-seconds", "60"
    )
    assert code == 2 and out == ""
    assert "OPENROUTER_API_KEY is not set" in err and "no fallback" in err


def _catalogue(model_id=MOCK_MODEL):
    return [
        {
            "id": model_id,
            "supported_parameters": ["tools", "structured_outputs", "reasoning"],
            "reasoning": {"supported_efforts": ["low", "medium", "high"]},
            "pricing": {"prompt": "0.000001", "completion": "0.000004"},
        }
    ]


def _response(text, turn):
    return {
        "id": f"resp_mock_{turn}",
        "object": "response",
        "created_at": 1,
        "model": MOCK_MODEL,
        "status": "completed",
        "error": None,
        "incomplete_details": None,
        "instructions": None,
        "metadata": {},
        "parallel_tool_calls": False,
        "tools": [],
        "tool_choice": "auto",
        "temperature": 1,
        "top_p": 1,
        "output": [
            {
                "type": "message",
                "id": f"msg_mock_{turn}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            }
        ],
        "usage": {
            "input_tokens": 1000,
            "output_tokens": 200,
            "total_tokens": 1200,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens_details": {"reasoning_tokens": 0},
            "cost": 0.0018,
        },
    }


def _mocked_hosted(monkeypatch, respond):
    """Real openrouter adapter + OpenAI client; catalogue and HTTP transport are mocked."""
    clients = []

    def client(**kwargs):
        clients.append({k: v for k, v in kwargs.items() if k != "api_key"})
        return AsyncOpenAI(
            **kwargs,
            http_client=httpx2.AsyncClient(
                transport=httpx2.MockTransport(respond), trust_env=False
            ),
        )

    def forbidden(*args, **kwargs):
        raise AssertionError("hosted mode must not fall back to the scripted model")

    monkeypatch.setenv("OPENROUTER_API_KEY", FAKE_KEY)
    monkeypatch.setattr(provider_module, "available_models", _catalogue)
    monkeypatch.setattr(provider_module, "AsyncOpenAI", client)
    monkeypatch.setattr(example, "InvestigationScriptedModel", forbidden)
    return clients


HOSTED_ARGS = ("--live", "--model", MOCK_MODEL, "--max-dollars", "0.5", "--max-seconds", "120")


def test_hosted_adapter_round_trip_over_mocked_http(capsys, monkeypatch):
    payloads, headers, publics = [], [], []

    def respond(request):
        payload = json.loads(request.content)
        payloads.append(payload)
        headers.append(request.headers.get("authorization"))
        user = next(item for item in payload["input"] if item.get("role") == "user")
        content = user["content"]
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content)
        public = expand(json.loads(content))
        publics.append(public)
        # A stand-in "model" that reads only the public request, like the scripted fixture.
        wanted = [read_public_note(f) for f in public["observation"]["features"]]
        receipts = public.get("executed_results", [])
        if public.get("stage") == "writer":
            findings = []
            for target in wanted:
                hit = next(r for r in receipts if r["request"] == target.model_dump())
                value = hit["effect"]
                direction = "increase" if value >= 2 else "decrease" if value <= -2 else "stable"
                findings.append(
                    {
                        "feature": target.feature,
                        "direction": direction,
                        "effect": value,
                        "evidence_ref": hit["receipt"],
                        "qualification": "Mocked hosted response over invented data.",
                    }
                )
            answer = {"findings": findings, "synthesis": "Mocked.", "limitations": []}
        else:
            done = [r["request"] for r in receipts]
            answer = {
                "requests": [w.model_dump() for w in wanted if w.model_dump() not in done][
                    : public["analysis_allowance"]
                ],
                "rationale": "Mocked plan from public notes.",
            }
        return httpx2.Response(200, json=_response(json.dumps(answer), len(payloads)))

    clients = _mocked_hosted(monkeypatch, respond)
    code, out, err = run_cli(capsys, *HOSTED_ARGS)
    assert code == 0, out + err
    assert "HOSTED openai/mock-model-for-tests via OpenRouter" in out
    assert "Supported conclusions: 3/3" in out and "Provider-reported usage" in out
    assert FAKE_KEY not in out + err
    assert _only_local_trace_processor()
    assert headers and all(h == f"Bearer {FAKE_KEY}" for h in headers)
    assert clients == [
        {
            "base_url": "https://openrouter.ai/api/v1",
            "max_retries": 0,
            "timeout": 120.0,
        }
    ]
    assert len(payloads) == 3  # investigator, follow-up, writer
    for payload in payloads:
        assert payload["model"] == MOCK_MODEL
        assert payload["store"] is False
        assert payload["reasoning"]["effort"] == "high"
        routing = payload["provider"]
        assert routing["allow_fallbacks"] is False and routing["data_collection"] == "deny"
    for public in publics:  # the hidden reference never travels with the request
        assert not {"admissible", "provenance_valid", "family"} & set(_keys(public))
        assert "987654321" not in json.dumps(public)


def test_hosted_provider_error_fails_once_per_stage_without_fallback(capsys, monkeypatch):
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        return httpx2.Response(500, json={"error": {"message": "mock outage", "code": 500}})

    _mocked_hosted(monkeypatch, respond)
    code, out, err = run_cli(capsys, *HOSTED_ARGS, "--json")
    result = json.loads(out)
    assert code == 1 and result["passed"] is False and result["answer"] is None
    assert result["verification"]["stages"] == {
        "investigator": "http_500",
        "followup": "http_500",
        "writer": "http_500",
    }
    assert len(payloads) == 3  # one attempt per stage: no retries
    assert FAKE_KEY not in out + err


def test_unknown_hosted_model_is_refused_before_inference(capsys, monkeypatch):
    payloads = []
    _mocked_hosted(monkeypatch, lambda request: payloads.append(request))
    code, out, err = run_cli(
        capsys,
        "--live",
        "--model",
        "openai/not-in-catalogue",
        "--max-dollars",
        "0.5",
        "--max-seconds",
        "60",
    )
    assert code == 2 and out == "" and payloads == []
    assert "not found in the provider catalogue" in err
