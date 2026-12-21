"""Experiment tracking with MLflow, optional.

Every pipeline run logs its parameters, headline metrics and report files, so runs can be
compared later (`mlflow ui`). Off unless MLFLOW_TRACKING_URI is set or --track is passed, and a
no-op if mlflow is not installed, so CI and the API never depend on it.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any


def log_run(name: str, params: dict[str, Any], metrics: dict[str, float], files: list[Path],
            enabled: bool | None = None) -> str | None:
    if enabled is None:
        enabled = bool(os.environ.get("MLFLOW_TRACKING_URI"))
    if not enabled:
        return None
    try:
        import mlflow
    except ImportError:
        print("tracking skipped: pip install mlflow")
        return None
    mlflow.set_experiment(os.environ.get("MLFLOW_EXPERIMENT_NAME", "crypto-aml"))
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        for f in files:
            if Path(f).exists():
                mlflow.log_artifact(str(f))
        return run.info.run_id


def headline_metrics(results: dict[str, Any]) -> dict[str, float]:
    """The numbers worth comparing across runs, flattened for MLflow."""
    m: dict[str, float] = {}
    for row in results.get("grid", []):
        key = re.sub(r"[^\w.-]+", "_", f"{row['model']}.{row['features']}")
        m[f"f1.{key}"] = row["illicit_f1"]
        m[f"pr_auc.{key}"] = row["pr_auc"]
    b = results.get("final_at_review_budget", {})
    for k in ("illicit_precision", "illicit_recall", "illicit_f1", "threshold"):
        if isinstance(b.get(k), int | float):
            m[f"budget.{k}"] = b[k]
    r = results.get("rolling") or {}
    for k in ("f1_static_after_break", "f1_rolling_after_break"):
        if isinstance(r.get(k), int | float):
            m[f"rolling.{k}"] = r[k]
    a = results.get("agent") or {}
    if isinstance(a.get("pass_rate"), int | float):
        m["agent.pass_rate"] = a["pass_rate"]
    return m
