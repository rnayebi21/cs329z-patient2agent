"""Scripted SDK control driven only by the current public request and tool outputs.

No task fixtures, source records, expected answers or evaluators are imported.
This exercises real tool dispatch and role boundaries, not language-model ability.
"""

import json

from agents import Model
from agents.items import ModelResponse
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

SCRIPTED_MODEL_ID = "scripted-multimodal-recovery-v1"


def public_request(input):
    messages = [{"role": "user", "content": input}] if isinstance(input, str) else input
    for item in messages:
        if item.get("role") != "user":
            continue
        content = item.get("content")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content)
        if isinstance(content, str):
            request = json.loads(content)
            if isinstance(request, dict) and "task_id" in request:
                return request
    raise ValueError("scripted integration model requires a public request")


def tool_call(name, request, index):
    call_id = f"integration_offline_call_{index}"
    return ResponseFunctionToolCall(
        id=call_id,
        call_id=call_id,
        name=name,
        arguments=json.dumps({"request": request}),
        type="function_call",
        status="completed",
    )


def answer_message(answer):
    return ResponseOutputMessage(
        id="integration_offline_answer",
        role="assistant",
        status="completed",
        type="message",
        content=[
            ResponseOutputText(
                text=json.dumps(answer, allow_nan=False), annotations=[], type="output_text"
            )
        ],
    )


def final_answer(public, comparisons):
    relationships = {c["relationship"] for c in comparisons}
    status = (
        "partial"
        if "specialist_unavailable" in relationships
        else "insufficient_evidence"
        if relationships
        <= {"processing_unreviewed", "insufficient_measurements", "unaligned_samples"}
        else "complete"
    )
    return {
        "contract_version": "multimodal-recovery-v1",
        "task_id": public["task_id"],
        "status": public.get("required_status", status),
        "findings": [
            c
            | {
                "explanation": "Descriptive relationship: "
                + c["relationship"]
                + ". This does not establish clinical recovery or symptom resolution."
            }
            for c in comparisons
        ],
        "clinical_recovery": "not_assessed",
        "symptom_resolution": "not_assessed",
    }


class MultimodalScriptedModel(Model):
    async def get_response(
        self,
        system_instructions,
        input,
        model_settings,
        tools,
        output_schema,
        handoffs,
        tracing,
        **kwargs,
    ):
        public = public_request(input)
        history = input if isinstance(input, list) else []
        issued = [
            json.loads(item["output"])
            for item in history
            if item.get("type") == "function_call_output"
        ]
        if any("error" in item for item in issued):
            raise ValueError("scripted integration model received a rejected request")
        facts = [item for item in issued if "row" in item]
        comparisons = [item for item in issued if "relationship" in item]
        features = public.get("features", ())
        if len(facts) < len(features):
            output = tool_call(
                "recovery_query", {"analyte_id": features[len(facts)]["analyte_id"]}, len(issued)
            )
        elif public.get("role") in ("clinical", "molecular"):
            output = answer_message(
                {
                    "task_id": public["task_id"],
                    "role": public["role"],
                    "findings": [
                        {
                            "analyte_id": fact["row"]["analyte_id"],
                            "fact_id": fact["fact_id"],
                            "direction": fact["row"]["direction"],
                            "explanation": "Issued within-feature numerical evidence only.",
                        }
                        for fact in facts
                    ],
                }
            )
        elif "accepted_comparisons" in public:
            output = answer_message(final_answer(public, public["accepted_comparisons"]))
        elif len(comparisons) < len(public["pairs"]):
            output = tool_call(
                "integration_query",
                {"pair_id": public["pairs"][len(comparisons)]["pair_id"]},
                len(issued),
            )
        elif public.get("role") == "single":
            output = answer_message(final_answer(public, comparisons))
        else:
            output = answer_message({"task_id": public["task_id"], "comparisons": comparisons})
        return ModelResponse(
            output=[output],
            usage=Usage(requests=1, input_tokens=100, output_tokens=50, total_tokens=150),
            response_id=None,
            raw_usage={"cost": 0.0},
        )

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError("scripted integration runs do not support streaming")
