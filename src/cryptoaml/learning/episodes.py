"""Episodes: one transaction's tool outputs, frozen so generation, scoring and training can run
anywhere (a Kaggle GPU) without the dataset or the scoring model.

Why the tool calls are frozen: with prompt v2 every model in the comparison called the same three
tools in the same order without errors; all failures were in the final report. So an episode is
"these three tool results -> write the report", and that report is what the model learns to write.
The live agent (agent.py) still runs the full tool loop; `trajectory_messages` reproduces exactly
what it sends.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cryptoaml.agent.agent import SYSTEM_PROMPT_V2
from cryptoaml.agent.tools import TOOL_SPECS_V2

TOOL_ORDER = ("get_transaction", "get_neighbours", "get_step_stats")


class FrozenContext:
    """Same read interface as InvestigationContext, answered from saved tool outputs.
    The checker (evaluate_agent.check_report) only reads through these three methods."""

    def __init__(self, episodes: list[dict[str, Any]]) -> None:
        self._tx = {int(e["tx_id"]): e["tools"] for e in episodes}
        self._steps = {int(e["tools"]["get_step_stats"]["time_step"]): e["tools"]["get_step_stats"] for e in episodes}

    def get_transaction(self, tx_id: int) -> dict[str, Any]:
        t = self._tx.get(int(tx_id))
        return t["get_transaction"] if t else {"error": f"unknown tx_id {tx_id}"}

    def get_neighbours(self, tx_id: int, limit: int = 10) -> dict[str, Any]:
        t = self._tx.get(int(tx_id))
        return t["get_neighbours"] if t else {"error": f"unknown tx_id {tx_id}"}

    def get_step_stats(self, time_step: int) -> dict[str, Any]:
        return self._steps.get(int(time_step), {"error": f"unknown time_step {time_step}"})


def freeze(ctx: Any, tx_id: int, split: str) -> dict[str, Any]:
    """Run the three tools once, exactly as the agent's prompt v2 asks, and save their outputs."""
    tx = ctx.get_transaction(int(tx_id))
    return {
        "tx_id": int(tx_id),
        "split": split,
        "tools": {
            "get_transaction": tx,
            "get_neighbours": ctx.get_neighbours(int(tx_id)),
            "get_step_stats": ctx.get_step_stats(tx["time_step"]),
        },
    }


def trajectory_messages(episode: dict[str, Any]) -> list[dict[str, Any]]:
    """The conversation up to the point where the model writes its report.

    Tool-call arguments are dicts (what Hugging Face chat templates expect); the OpenAI wire
    format carries the same arguments as a JSON string.
    """
    tx = episode["tools"]["get_transaction"]
    args = {
        "get_transaction": {"tx_id": episode["tx_id"]},
        "get_neighbours": {"tx_id": episode["tx_id"]},
        "get_step_stats": {"time_step": tx["time_step"]},
    }
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_V2},
        {"role": "user", "content": f"Investigate transaction {episode['tx_id']}."},
    ]
    for i, name in enumerate(TOOL_ORDER):
        call_id = f"call_{i}"
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": args[name]}}]})
        msgs.append({"role": "tool", "tool_call_id": call_id, "name": name,
                     "content": json.dumps(episode["tools"][name])})
    return msgs


def render_prompt(tokenizer: Any, episode: dict[str, Any]) -> str:
    """Prompt text for generation and training, rendered once by the model's own chat template."""
    return tokenizer.apply_chat_template(
        trajectory_messages(episode), tools=TOOL_SPECS_V2, tokenize=False, add_generation_prompt=True
    )


def load_episodes(path: str | Path, split: str | None = None) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [r for r in rows if split is None or r["split"] == split]
