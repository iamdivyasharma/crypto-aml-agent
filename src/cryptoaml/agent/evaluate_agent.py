"""Programmatic evaluation of investigation reports.

Checks are deterministic, so the same report always gets the same verdict, and every
failure points at a specific field. An LLM judge can be added for summary quality,
but grounding is checked by code.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from statistics import mean
from typing import Any

from cryptoaml.agent.agent import AgentResult
from cryptoaml.agent.schema import ACTION_FOR_LEVEL, InvestigationReport, expected_level
from cryptoaml.agent.tools import InvestigationContext

NUM = re.compile(r"-?\d+(?:\.\d+)?")


@dataclass
class ReportCheck:
    tx_id: int
    schema_valid: bool
    score_matches_tool: bool = False
    level_consistent: bool = False
    action_consistent: bool = False
    evidence_grounded: bool = False
    cites_top_reason: bool = False
    summary_numbers_grounded: bool = False

    @property
    def passed(self) -> bool:
        return all(
            [
                self.schema_valid,
                self.score_matches_tool,
                self.level_consistent,
                self.action_consistent,
                self.evidence_grounded,
                self.summary_numbers_grounded,
            ]
        )


def _tool_value(ctx: InvestigationContext, tool: str, field: str, tx: dict[str, Any]) -> Any:
    if tool == "get_transaction":
        if field in tx:
            return tx[field]
        for r in tx["top_reasons"]:
            if r["feature"] == field:
                return r["value"]
        return None
    if tool == "get_neighbours":
        return ctx.get_neighbours(tx["tx_id"]).get(field)
    if tool == "get_step_stats":
        return ctx.get_step_stats(tx["time_step"]).get(field)
    return None


def _numbers(obj: Any) -> list[float]:
    """All numeric values in a nested tool output."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        return [float(obj)]
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _numbers(v)]
    return []


def _close(a: Any, b: Any, tol: float = 1e-3) -> bool:
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def check_report(ctx: InvestigationContext, tx_id: int, report: InvestigationReport | None) -> ReportCheck:
    if report is None:
        return ReportCheck(tx_id=tx_id, schema_valid=False)
    tx = ctx.get_transaction(tx_id)
    level = expected_level(tx["risk_score"])
    grounded = all(_close(e.value, _tool_value(ctx, e.source_tool, e.field, tx)) for e in report.evidence)
    reason_features = {r["feature"] for r in tx["top_reasons"]}
    # Numbers the summary may mention: only those present in tool outputs (never the report's own claims).
    allowed_numbers = set(_numbers(tx))
    allowed_numbers |= set(_numbers(ctx.get_neighbours(tx_id)))
    allowed_numbers |= set(_numbers(ctx.get_step_stats(tx["time_step"])))
    summary_nums = [float(n) for n in NUM.findall(report.summary)]
    return ReportCheck(
        tx_id=tx_id,
        schema_valid=True,
        score_matches_tool=_close(report.risk_score, tx["risk_score"]),
        level_consistent=report.risk_level == level,
        action_consistent=report.recommended_action == ACTION_FOR_LEVEL[report.risk_level],
        evidence_grounded=grounded,
        cites_top_reason=(not reason_features) or any(e.field in reason_features for e in report.evidence),
        summary_numbers_grounded=all(any(_close(n, a) for a in allowed_numbers) for n in summary_nums),
    )


def summarise(checks: list[ReportCheck], results: list[AgentResult]) -> dict[str, float]:
    n = len(checks)
    if n == 0:
        return {}
    rate = lambda attr: sum(getattr(c, attr) for c in checks) / n  # noqa: E731
    return {
        "n_reports": n,
        "pass_rate": sum(c.passed for c in checks) / n,
        "schema_valid_rate": rate("schema_valid"),
        "score_match_rate": rate("score_matches_tool"),
        "level_consistent_rate": rate("level_consistent"),
        "action_consistent_rate": rate("action_consistent"),
        "evidence_grounded_rate": rate("evidence_grounded"),
        "cites_top_reason_rate": rate("cites_top_reason"),
        "summary_numbers_grounded_rate": rate("summary_numbers_grounded"),
        "mean_latency_s": mean(r.latency_s for r in results),
        "mean_tool_calls": mean(len(r.tool_calls) for r in results),
        "total_input_tokens": sum(r.input_tokens for r in results),
        "total_output_tokens": sum(r.output_tokens for r in results),
    }
