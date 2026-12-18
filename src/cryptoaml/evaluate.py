"""Metrics for imbalanced fraud detection. Accuracy is deliberately not reported."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def precision_at_k(y: np.ndarray, scores: np.ndarray, k: int) -> float:
    top = np.argsort(-scores)[:k]
    return float(np.mean(y[top])) if k > 0 else 0.0


def classification_report(y: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    pred = (scores >= threshold).astype(int)
    k = max(1, round(0.05 * len(y)))
    return {
        "illicit_precision": float(precision_score(y, pred, zero_division=0)),
        "illicit_recall": float(recall_score(y, pred, zero_division=0)),
        "illicit_f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(set(y)) > 1 else float("nan"),
        "precision_at_top5pct": precision_at_k(y, scores, k),
        "brier": float(brier_score_loss(y, scores)),
        "n_test": len(y),
        "illicit_rate_test": float(np.mean(y)),
    }


def f1_by_time_step(test: pd.DataFrame, scores: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """Illicit F1 per time step: shows whether performance holds up as behaviour changes."""
    df = test[["time_step", "label"]].copy()
    df["pred"] = (scores >= threshold).astype(int)
    rows = []
    for step, g in df.groupby("time_step"):
        rows.append(
            {
                "time_step": int(step),
                "n": len(g),
                "illicit": int(g["label"].sum()),
                "f1": float(f1_score(g["label"], g["pred"], zero_division=0)),
            }
        )
    return pd.DataFrame(rows)
