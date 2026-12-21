"""Reward = the checker. No human labels and no LLM judge: every report is scored by code against
the tool outputs it was written from (checker v3, the strictest version)."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from cryptoaml.agent.agent import _strip_fences
from cryptoaml.agent.evaluate_agent import check_report
from cryptoaml.agent.schema import InvestigationReport

CHECKS = (
    "schema_valid", "score_matches_tool", "level_consistent", "action_consistent",
    "evidence_grounded", "cites_top_reason", "summary_numbers_grounded", "claims_consistent",
)


def parse(text: str) -> InvestigationReport | None:
    try:
        return InvestigationReport.model_validate_json(_strip_fences(text))
    except (ValidationError, ValueError):
        return None


def score(ctx: Any, tx_id: int, text: str) -> dict[str, Any]:
    """passed: all checks pass. reward: 1.0 for a pass, otherwise the share of checks passed scaled
    to [0, 0.5), so any passing report outranks every failing one and an invalid one scores 0."""
    report = parse(text)
    c = check_report(ctx, int(tx_id), report)
    checks = {k: bool(getattr(c, k)) for k in CHECKS}
    passed = bool(c.passed)
    reward = 1.0 if passed else (0.0 if report is None else 0.5 * sum(checks.values()) / (len(CHECKS) + 1))
    return {"passed": passed, "reward": round(reward, 4), "checks": checks,
            "evidence_labels": list(c.evidence_labels or ())}
