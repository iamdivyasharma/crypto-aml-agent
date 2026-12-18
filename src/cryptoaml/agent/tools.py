"""Read-only tools the agent can call. Every number in a report must come from one of these."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class InvestigationContext:
    scored: pd.DataFrame  # txId, time_step, risk_score, graph features
    edges: pd.DataFrame  # src, dst
    reasons: dict[int, list[dict[str, Any]]]  # txId -> SHAP reason codes

    def __post_init__(self) -> None:
        self._by_id = self.scored.set_index("txId")

    def get_transaction(self, tx_id: int) -> dict[str, Any]:
        if tx_id not in self._by_id.index:
            return {"error": f"unknown tx_id {tx_id}"}
        row = self._by_id.loc[tx_id]
        return {
            "tx_id": int(tx_id),
            "time_step": int(row["time_step"]),
            "risk_score": round(float(row["risk_score"]), 4),
            "in_degree": int(row["in_degree"]),
            "out_degree": int(row["out_degree"]),
            "pagerank": round(float(row["pagerank"]), 6),
            "top_reasons": [
                {"feature": r["feature"], "value": round(float(r["value"]), 4), "shap": round(float(r["shap"]), 4)}
                for r in self.reasons.get(int(tx_id), [])
            ],
        }

    def get_neighbours(self, tx_id: int, limit: int = 10) -> dict[str, Any]:
        out_n = self.edges.loc[self.edges["src"] == tx_id, "dst"].tolist()
        in_n = self.edges.loc[self.edges["dst"] == tx_id, "src"].tolist()
        rows = []
        for direction, ids in (("sends_to", out_n), ("receives_from", in_n)):
            for n in ids:
                if n in self._by_id.index:
                    rows.append(
                        {
                            "tx_id": int(n),
                            "direction": direction,
                            "risk_score": round(float(self._by_id.loc[n, "risk_score"]), 4),
                        }
                    )
        rows.sort(key=lambda r: -r["risk_score"])
        high = [r for r in rows if r["risk_score"] >= 0.8]
        return {
            "tx_id": int(tx_id),
            "n_neighbours": len(rows),
            "n_high_risk_neighbours": len(high),
            "neighbours": rows[:limit],
        }

    def get_step_stats(self, time_step: int) -> dict[str, Any]:
        step = self.scored[self.scored["time_step"] == time_step]
        return {
            "time_step": int(time_step),
            "n_transactions": len(step),
            "mean_risk_score": round(float(step["risk_score"].mean()), 4) if len(step) else 0.0,
            "share_high_risk": round(float((step["risk_score"] >= 0.8).mean()), 4) if len(step) else 0.0,
        }

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        tools = {
            "get_transaction": self.get_transaction,
            "get_neighbours": self.get_neighbours,
            "get_step_stats": self.get_step_stats,
        }
        if name not in tools:
            return {"error": f"unknown tool {name}"}
        return tools[name](**args)


TOOL_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "get_transaction",
            "description": "Risk score, graph features and SHAP reason codes for one transaction.",
            "parameters": {
                "type": "object",
                "properties": {"tx_id": {"type": "integer"}},
                "required": ["tx_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_neighbours",
            "description": "Transactions this one sends to or receives from, with their risk scores.",
            "parameters": {
                "type": "object",
                "properties": {"tx_id": {"type": "integer"}, "limit": {"type": "integer"}},
                "required": ["tx_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_step_stats",
            "description": "Baseline risk statistics for all transactions in one time step.",
            "parameters": {
                "type": "object",
                "properties": {"time_step": {"type": "integer"}},
                "required": ["time_step"],
            },
        },
    },
]
