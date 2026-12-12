"""Record-Q&A evaluation inspired by Heydari et al., Nature (2026).

See docs/design/evaluation-pilot.md for attribution and task definitions.
This independently written synthetic evaluation is not the published PHA benchmark.
"""

EVALUATION_VERSION = "ipop-record-qa-v1"

ATTRIBUTION = {
    "citation": (
        "Heydari, A. A., Gu, K., Srinivas, V. et al. "
        "The anatomy of a personal health agent. Nature 659, 197–207 (2026)."
    ),
    "doi": "10.1038/s41586-026-11161-8",
    "paper_url": "https://www.nature.com/articles/s41586-026-11161-8",
    "upstream_repository": "https://github.com/Google-Health/consumer-health-research",
    "upstream_path": "personal_health_agent",
    "reviewed_commit": "3e9d1e4877a54cf81ce8ef34085006952dd19601",
    "adapted_methods": (
        "DS analysis-planning rubric and explicit specifications with numerical correctness tests; "
        "Supplementary Information C.3–C.4."
    ),
    "implementation": (
        "Independent code, questions, synthetic records, and reference answers. "
        "No upstream code or participant data copied; not a reproduction of PHA scores."
    ),
}
