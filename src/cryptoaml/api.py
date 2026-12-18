"""FastAPI service over the artifacts written by scripts/run_pipeline.py."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException

from cryptoaml.agent.agent import make_agent
from cryptoaml.agent.evaluate_agent import check_report
from cryptoaml.agent.tools import InvestigationContext

ARTIFACTS = Path(os.environ.get("CRYPTOAML_ARTIFACTS", "artifacts"))

app = FastAPI(title="crypto-aml-agent")


@lru_cache(maxsize=1)
def context() -> InvestigationContext:
    if not (ARTIFACTS / "scored.csv").exists():
        raise HTTPException(503, "Run scripts/run_pipeline.py first to create artifacts/")
    scored = pd.read_csv(ARTIFACTS / "scored.csv")
    edges = pd.read_csv(ARTIFACTS / "edges.csv")
    reasons = {int(k): v for k, v in json.loads((ARTIFACTS / "reasons.json").read_text()).items()}
    return InvestigationContext(scored=scored, edges=edges, reasons=reasons)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/transactions/{tx_id}")
def transaction(tx_id: int) -> dict:
    result = context().get_transaction(tx_id)
    if "error" in result:
        raise HTTPException(404, result["error"])
    return result


@app.post("/investigate/{tx_id}")
def investigate(tx_id: int) -> dict:
    ctx = context()
    if "error" in ctx.get_transaction(tx_id):
        raise HTTPException(404, f"unknown tx_id {tx_id}")
    result = make_agent(ctx).run(tx_id)
    check = check_report(ctx, tx_id, result.report)
    return {
        "report": result.report.model_dump() if result.report else None,
        "checks": check.__dict__ | {"passed": check.passed},
        "tool_calls": result.tool_calls,
        "error": result.error,
    }
