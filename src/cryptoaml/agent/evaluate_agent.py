"""Programmatic evaluation of investigation reports.

Checks are deterministic, so the same report always gets the same verdict, and every
failure points at a specific field. An LLM judge can be added for summary quality,
but grounding is checked by code.

Evidence addressing: an evidence item's `field` is a path into the named tool's JSON output
("risk_score", "top_reasons[0].value", "neighbours[0].risk_score"). A top-reason feature name
("local_52") is accepted as shorthand for that reason's value. With allow_paths=False only
top-level keys and feature names resolve: the stricter v1 rule, kept for comparison.

Every evidence item gets a label, so failures can be counted by cause (error analysis):
  ok               the value at the path equals the reported value
  value_mismatch   the path resolves in the named tool, but the value differs
  wrong_tool       the path does not resolve in the named tool but does in another one
  bad_path         the path resolves in no tool output
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from statistics import mean
from typing import Any

from cryptoaml.agent.agent import AgentResult
from cryptoaml.agent.schema import ACTION_FOR_LEVEL, InvestigationReport, expected_level
from cryptoaml.agent.tools import InvestigationContext

NUM = re.compile(r"-?\d+(?:\.\d+)?")  # checker v1: also matched digits inside names like local_52
# checker v2: a number standing alone (not part of a name such as local_52), with an optional %.
NUM_V2 = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])(%?)")
# Thresholds the tool contract and policy state (risk_score >= 0.8 is high, >= 0.5 medium).
POLICY_CONSTANTS = {0.8, 0.5}
TOP_REASON_PATH = re.compile(r"^top_reasons\[\d+\]")
PATH = re.compile(r"^[A-Za-z_]\w*(?:\[\d+\]|\.[A-Za-z_]\w*)*$")
STEP = re.compile(r"\[(\d+)\]|\.?([A-Za-z_]\w*)")
TOOLS = ("get_transaction", "get_neighbours", "get_step_stats")
MISSING = object()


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
    evidence_labels: tuple[str, ...] = ()
    claims_consistent: bool = True  # checker v3: each claim sentence states its own evidence value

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
                self.claims_consistent,
            ]
        )


def resolve_path(obj: Any, path: str) -> Any:
    """Follow "a.b[0].c" through nested dicts and lists; MISSING if any step fails."""
    if not PATH.match(path):
        return MISSING
    cur = obj
    for idx, key in STEP.findall(path):
        if key:
            if not isinstance(cur, dict) or key not in cur:
                return MISSING
            cur = cur[key]
        else:
            i = int(idx)
            if not isinstance(cur, list) or i >= len(cur):
                return MISSING
            cur = cur[i]
    return cur


def _tool_output(ctx: InvestigationContext, tool: str, tx: dict[str, Any]) -> dict[str, Any] | None:
    if tool == "get_transaction":
        return tx
    if tool == "get_neighbours":
        return ctx.get_neighbours(tx["tx_id"])
    if tool == "get_step_stats":
        return ctx.get_step_stats(tx["time_step"])
    return None


def _tool_value(ctx: InvestigationContext, tool: str, field: str, tx: dict[str, Any], allow_paths: bool = True) -> Any:
    out = _tool_output(ctx, tool, tx)
    if out is None:
        return MISSING
    if allow_paths:
        value = resolve_path(out, field)
    else:
        value = out.get(field, MISSING)
        if isinstance(value, dict | list):
            value = MISSING
    if value is MISSING and tool == "get_transaction":
        for r in tx["top_reasons"]:
            if r["feature"] == field:
                return r["value"]
    return value


def evidence_label(ctx: InvestigationContext, tx: dict[str, Any], e: Any, allow_paths: bool = True) -> str:
    value = _tool_value(ctx, e.source_tool, e.field, tx, allow_paths)
    if value is not MISSING:
        return "ok" if _close(e.value, value) else "value_mismatch"
    others = [t for t in TOOLS if t != e.source_tool]
    if any(_tool_value(ctx, t, e.field, tx, allow_paths) is not MISSING for t in others):
        return "wrong_tool"
    return "bad_path"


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
    if isinstance(b, dict | list) or b is MISSING:
        return False
    try:
        return abs(float(a) - float(b)) <= tol
    except (TypeError, ValueError):
        return str(a) == str(b)


def _summary_numbers(summary: str, checker: str) -> list[tuple[float, bool]]:
    """(number, written_as_percent) pairs the summary states."""
    if checker == "v1":
        return [(float(n), False) for n in NUM.findall(summary)]
    return [(float(m.group(0).rstrip("%")), m.group(1) == "%") for m in NUM_V2.finditer(summary)]


def _number_grounded(n: float, percent: bool, allowed: set[float]) -> bool:
    candidates = [n / 100, n] if percent else [n]
    return any(_close(c, a) for c in candidates for a in allowed)


def claim_matches_value(claim: str, value: Any) -> bool:
    """Checker v3: a claim sentence that states numbers must state its evidence value.

    Found by reading reports that passed v2: the evidence value was right (1 high-risk
    neighbour) but the sentence said "2 of the neighbours are high risk". Threshold
    mentions (0.8) are ignored; a percentage matches its fraction to rounding.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return True
    nums = [(n, pct) for n, pct in _summary_numbers(claim, "v2") if not (n in POLICY_CONSTANTS and not pct)]
    if not nums:
        return True
    return any(abs((n / 100 if pct else n) - value) <= 6e-4 or abs(n - value) <= 1e-3 for n, pct in nums)


def unexplained_numbers(ctx: InvestigationContext, tx_id: int, report: InvestigationReport) -> list[str]:
    """Numbers in the summary that no tool output or stated policy supports (checker v2)."""
    allowed = _allowed_numbers(ctx, tx_id)
    return [f"{n:g}{'%' if pct else ''}" for n, pct in _summary_numbers(report.summary, "v2")
            if not _number_grounded(n, pct, allowed)]


def _allowed_numbers(ctx: InvestigationContext, tx_id: int, checker: str = "v2") -> set[float]:
    tx = ctx.get_transaction(tx_id)
    allowed = set(_numbers(tx))
    allowed |= set(_numbers(ctx.get_neighbours(tx_id)))
    allowed |= set(_numbers(ctx.get_step_stats(tx["time_step"])))
    if checker == "v2":
        allowed |= POLICY_CONSTANTS
        neighbours = ctx.get_neighbours(tx_id).get("neighbours", [])
        allowed.add(float(len(neighbours)))  # "2 neighbours" counts the list it was given
    return allowed


def check_report(
    ctx: InvestigationContext, tx_id: int, report: InvestigationReport | None, allow_paths: bool = True,
    checker: str = "v3",
) -> ReportCheck:
    """Score one report.

    checker v3 = v2 plus: each evidence claim sentence must state the same number as its value.
    checker v1 is the rule set the first runs were scored with. v2 fixes three false negatives
    found by reading v2 reports by hand: digits inside feature names (local_52) counted as claims;
    percentages (7.79% for 0.0779) and the documented 0.8 threshold were rejected; and a top reason
    cited by path (top_reasons[0].value, as the v2 prompt asks) did not count as citing it.
    Real errors (a wrong count, an invented 10%) still fail under v2.
    """
    if report is None:
        return ReportCheck(tx_id=tx_id, schema_valid=False)
    tx = ctx.get_transaction(tx_id)
    level = expected_level(tx["risk_score"])
    labels = tuple(evidence_label(ctx, tx, e, allow_paths) for e in report.evidence)
    grounded = all(label == "ok" for label in labels)
    reason_features = {r["feature"] for r in tx["top_reasons"]}
    # Numbers the summary may mention: only those in tool outputs or stated policy, never the report's own claims.
    allowed_numbers = _allowed_numbers(ctx, tx_id, "v1" if checker == "v1" else "v2")
    summary_nums = _summary_numbers(report.summary, "v1" if checker == "v1" else "v2")

    def cites(field: str) -> bool:
        return field in reason_features or (checker != "v1" and bool(TOP_REASON_PATH.match(field)))

    return ReportCheck(
        tx_id=tx_id,
        schema_valid=True,
        score_matches_tool=_close(report.risk_score, tx["risk_score"]),
        level_consistent=report.risk_level == level,
        action_consistent=report.recommended_action == ACTION_FOR_LEVEL[report.risk_level],
        evidence_grounded=grounded,
        cites_top_reason=(not reason_features) or any(cites(e.field) for e in report.evidence),
        summary_numbers_grounded=all(_number_grounded(n, pct, allowed_numbers) for n, pct in summary_nums),
        claims_consistent=checker != "v3" or all(claim_matches_value(e.claim, e.value) for e in report.evidence),
        evidence_labels=labels,
    )


def summarise(checks: list[ReportCheck], results: list[AgentResult]) -> dict[str, Any]:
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
        "schema_repairs": sum(r.repairs for r in results),
        "evidence_items": sum(len(c.evidence_labels) for c in checks),
        "evidence_labels": dict(Counter(lab for c in checks for lab in c.evidence_labels).most_common()),
    }
