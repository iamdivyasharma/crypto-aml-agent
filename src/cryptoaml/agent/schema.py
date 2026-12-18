"""Structured output the investigation agent must return."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

HIGH_RISK = 0.8
MEDIUM_RISK = 0.5


class Evidence(BaseModel):
    claim: str = Field(description="One sentence an analyst can check")
    source_tool: Literal["get_transaction", "get_neighbours", "get_step_stats"]
    field: str = Field(description="Exact field name from the tool output the claim relies on")
    value: float | int | str = Field(description="Exact value copied from that tool output")


class InvestigationReport(BaseModel):
    tx_id: int
    risk_score: float = Field(ge=0, le=1)
    risk_level: Literal["high", "medium", "low"]
    recommended_action: Literal["escalate", "monitor", "close"]
    evidence: list[Evidence] = Field(min_length=1)
    summary: str = Field(max_length=800)


def expected_level(score: float) -> str:
    if score >= HIGH_RISK:
        return "high"
    if score >= MEDIUM_RISK:
        return "medium"
    return "low"


ACTION_FOR_LEVEL = {"high": "escalate", "medium": "monitor", "low": "close"}
