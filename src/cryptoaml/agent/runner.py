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


def _done_rows(path: Path) -> dict[int, dict[str, Any]]:
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
                rows[int(row["tx_id"])] = row
            except (json.JSONDecodeError, KeyError, ValueError):
                continue  # a line cut off by an interrupted run
    return rows


def investigate(
    agent: Any, ctx: InvestigationContext, tx_ids: list[int], out_dir: Path, resume: bool = False
) -> dict[str, Any]:
    """With resume=True, transactions already in sample_reports.jsonl are kept and skipped, so a
    stopped run continues where it left off. The summary covers every transaction in tx_ids."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sample_reports.jsonl"
    done = _done_rows(path) if resume else {}
    if done:
        print(f"resuming: {len(done)} reports already saved")
    path.write_text("".join(json.dumps(done[t]) + "\n" for t in tx_ids if t in done))
    results, checks = [], []
    for t in tx_ids:
        if t in done:
            r, c = _from_row(ctx, done[t])
            results.append(r)
            checks.append(c)
    with path.open("a") as f:
        for i, tx_id in enumerate(tx_ids, 1):
            if tx_id in done:
                continue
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
        "resumed_reports": len(done),
        **summarise(checks, results),
        "tool_errors": sum(1 for r in results for x in r.tool_calls if x.get("error")),
    }
    (out_dir / "agent_eval.json").write_text(json.dumps(summary, indent=2))
    return summary


def _from_row(ctx: InvestigationContext, row: dict[str, Any]) -> tuple[Any, Any]:
    """Rebuild a result and re-check a saved report (used when resuming)."""
    from cryptoaml.agent.agent import AgentResult
    from cryptoaml.agent.schema import InvestigationReport

    report = InvestigationReport.model_validate(row["report"]) if row.get("report") else None
    calls = [{"name": n, "args": {}} for n in row.get("tool_calls", [])]
    calls += [{"name": "?", "args": {}, "error": e} for e in row.get("tool_errors", [])]
    result = AgentResult(
        report, row.get("raw", ""), calls, row.get("latency_s", 0.0), 0, 0, row.get("error"), row.get("repairs", 0)
    )
    return result, check_report(ctx, int(row["tx_id"]), report)
