"""Synthetic SDK plumbing fixture, not a model-performance result."""

from agents import Model
from agents.items import ModelResponse
from agents.usage import Usage

from patient2agent.agent.compact import expand
from patient2agent.agent.multimodal_offline import answer_message, public_request
from patient2agent.tasks.investigation import ComparisonRequest


def read_public_note(feature):
    note = feature["note"]
    return ComparisonRequest(
        feature=feature["id"],
        reference="recent" if "days 30–59" in note else "early",
        match_method="unbridged" in note,
        match_condition="distinct levels" in note,
        paired_only="anchor days only" in note,
    )


class InvestigationScriptedModel(Model):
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
        request = expand(public_request(input))
        wanted = [read_public_note(f) for f in request["observation"]["features"]]
        receipts = request.get("executed_results", [])
        if request.get("stage") == "writer":
            findings = []
            for target in wanted:
                receipt = next((r for r in receipts if r["request"] == target.model_dump()), None)
                value = receipt["effect"] if receipt else None
                direction = (
                    "insufficient"
                    if value is None
                    else ("increase" if value >= 2 else "decrease" if value <= -2 else "stable")
                )
                findings.append(
                    dict(
                        feature=target.feature,
                        direction=direction,
                        effect=value,
                        evidence_ref=receipt["receipt"] if receipt else "",
                        qualification="Synthetic comparison; no clinical interpretation.",
                    )
                )
            output = dict(
                findings=findings,
                synthesis="Scripted plumbing control.",
                limitations=["No clinical conclusion validated."],
            )
        else:
            executed = [r["request"] for r in receipts]
            requests = [r.model_dump() for r in wanted if r.model_dump() not in executed]
            output = dict(
                requests=requests[: request["analysis_allowance"]],
                rationale="Scripted reading of public provenance.",
            )
        return ModelResponse(
            output=[answer_message(output)],
            response_id=None,
            raw_usage={"cost": 0.0},
            usage=Usage(requests=1, input_tokens=100, output_tokens=50, total_tokens=150),
        )

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError
