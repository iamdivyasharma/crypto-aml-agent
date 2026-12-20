"""Run an agent over a list of transactions, check every report and write the results.

Shared by scripts/run_pipeline.py (end to end) and scripts/run_agent.py (agent only, from saved
artifacts, so prompt or model changes can be evaluated without retraining).
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from cryptoaml.agent.evaluate_agent import check_report, summarise
from cryptoaml.agent.tools import InvestigationContext


def load_context(artifacts: Path) -> InvestigationContext:
    scored = pd.read_csv(artifacts / "scored.csv")
    edges = pd.read_csv(artifacts / "edges.csv")
    reasons = {int(k): v for k, v in json.loads((artifacts / "reasons.json").read_text()).items()}
    return InvestigationContext(scored=scored, edges=edges, reasons=reasons)


def investigation_ids(ctx: InvestigationContext, n: int | None = None) -> list[int]:
    """The transactions the pipeline explained (those with reasons), highest risk first."""
    ids = sorted(ctx.reasons, key=lambda t: -float(ctx.get_transaction(t)["risk_score"]))
    return ids[:n] if n else ids


def investigate(agent: Any, ctx: InvestigationContext, tx_ids: list[int], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results, checks = [], []
    with (out_dir / "sample_reports.jsonl").open("w") as f:
        for i, tx_id in enumerate(tx_ids, 1):
            r = agent.run(int(tx_id))
            c = check_report(ctx, int(tx_id), r.report)
            results.append(r)
            checks.append(c)
            row = {
                "tx_id": int(tx_id),
                "report": r.report.model_dump() if r.report else None,
                "error": r.error,
                "checks": {k: v for k, v in asdict(c).items() if k != "tx_id"} | {"passed": c.passed},
                "tool_calls": [x["name"] for x in r.tool_calls],
                "tool_errors": [x["error"] for x in r.tool_calls if x.get("error")],
                "repairs": r.repairs,
                "latency_s": round(r.latency_s, 3),
            }
            if r.report is None:
                row["raw"] = r.raw[:2000]
            f.write(json.dumps(row) + "\n")
            f.flush()
            if getattr(agent, "name", "offline") != "offline":
                print(f"[{i}/{len(tx_ids)}] tx {tx_id}: {'pass' if c.passed else 'fail'} ({r.latency_s:.1f} s)")
    summary = {
        "agent": agent.name,
        **summarise(checks, results),
        "tool_errors": sum(1 for r in results for x in r.tool_calls if x.get("error")),
    }
    (out_dir / "agent_eval.json").write_text(json.dumps(summary, indent=2))
    return summary
