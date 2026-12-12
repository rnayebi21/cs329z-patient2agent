"""Preflight participant-use policy for new development evaluations.

Call this before data loading, credential access, or provider construction. This
gate checks the requested scope; the existing loaders still enforce participant
membership and consent. Historical artifacts and split assignments remain unchanged.
"""

POLICY_VERSION = "evaluation-development-only-v1"


class EvaluationPolicyError(PermissionError):
    """The requested evaluation scope is not covered by the frozen policy."""


def require_evaluation_scope(*, policy_version: str, cohort: str, split: str) -> dict[str, str]:
    """Allow only explicitly declared synthetic or real development evaluations.

    Pass the requested split even for synthetic-only runs: a conflicting held-out
    selector is an error, not an ignored option. Unknown versions fail closed so
    copying an old experiment configuration cannot silently adopt a new policy.

    The returned provenance contains only validated, fixed labels. It grants no
    spending permission and does not replace the loader, consent, hosted-use,
    blinding, or persistence checks. Real data must not be relabeled synthetic.
    """
    if type(policy_version) is not str or policy_version != POLICY_VERSION:
        raise EvaluationPolicyError("A supported participant-use policy version is required.")
    if type(cohort) is not str or cohort not in {"synthetic", "real"}:
        raise EvaluationPolicyError("The evaluation cohort must be explicitly synthetic or real.")
    if type(split) is not str or split != "development":
        raise EvaluationPolicyError(
            "This participant-use policy permits development evaluation only; "
            "held-out or other splits require a separately reviewed policy."
        )
    return {"policy_version": POLICY_VERSION, "cohort": cohort, "split": split}
