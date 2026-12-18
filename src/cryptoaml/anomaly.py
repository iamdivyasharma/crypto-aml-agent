"""Unsupervised anomaly score as a safety net for patterns the classifier never saw.

A supervised model only recognises the illicit behaviour in its training labels. An Isolation
Forest needs no labels: it scores how unusual a transaction is compared with the training period.
The experiment keeps the analyst budget fixed and moves part of it from the classifier's top scores
to the most anomalous transactions the classifier did not flag, then compares recall before and
after the known break.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def fit_anomaly(train_x: pd.DataFrame, seed: int = 42) -> IsolationForest:
    return IsolationForest(n_estimators=300, max_samples=4096, random_state=seed, n_jobs=-1).fit(train_x)


def anomaly_scores(model: IsolationForest, x: pd.DataFrame) -> np.ndarray:
    """Higher = more anomalous."""
    return -model.score_samples(x)


def budget_flags(clf_scores: np.ndarray, anom_scores: np.ndarray, budget: float, anomaly_share: float) -> np.ndarray:
    """Flag `budget` of rows: (1 - anomaly_share) of it by classifier rank, the rest by anomaly rank
    among rows the classifier did not already flag."""
    n = len(clf_scores)
    k_total = max(1, round(budget * n))
    k_anom = round(anomaly_share * k_total)
    k_clf = k_total - k_anom
    flags = np.zeros(n, dtype=bool)
    if k_clf:
        flags[np.argsort(-clf_scores)[:k_clf]] = True
    if k_anom:
        order = [i for i in np.argsort(-anom_scores) if not flags[i]]
        flags[order[:k_anom]] = True
    return flags


def recall_by_period(test: pd.DataFrame, flags: np.ndarray, known_break: int) -> dict[str, float]:
    y = test["label"].to_numpy()
    before = (test["time_step"] < known_break).to_numpy()
    out = {}
    for name, mask in (("before_break", before), ("after_break", ~before), ("all", np.ones_like(before))):
        pos = (y == 1) & mask
        flagged = flags & mask
        out[f"recall_{name}"] = float((flags & pos).sum() / max(1, pos.sum()))
        out[f"precision_{name}"] = float((flagged & (y == 1)).sum() / max(1, flagged.sum()))
    return out
