"""Label-free drift monitoring per time step.

In production, labels for a period arrive weeks later, so a monitor can only use what is known
at scoring time: the input features and the model's own scores. This module measures, for every
time step, how far the input distribution has moved from the training period (Population
Stability Index, PSI) and what share of transactions the model flags.

The alert threshold is not a rule of thumb: it is calibrated on the training period itself. Each
training step is compared with the other training steps (leave one out), and the alert fires when
a new step drifts more than the training period ever did (mean + k standard deviations).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

EPS = 1e-4


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index of `current` against `reference`, using reference quantile bins."""
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    ref, cur = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def mean_feature_psi(ref: pd.DataFrame, cur: pd.DataFrame, cols: list[str]) -> float:
    return float(np.mean([psi(ref[c].to_numpy(float), cur[c].to_numpy(float)) for c in cols]))


@dataclass
class DriftReport:
    table: pd.DataFrame  # one row per time step
    threshold: float
    first_alert_step: int | None
    false_alarms_before: int  # alerts in test steps before `known_break`, if given


def monitor(
    nodes: pd.DataFrame,
    scores: np.ndarray,
    cols: list[str],
    train_last_step: int,
    flag_threshold: float,
    k: float = 3.0,
    known_break: int | None = None,
) -> DriftReport:
    """Per-step mean feature PSI vs the training period, flag rate, and calibrated alerts.

    `nodes` holds every transaction (labelled or not); `scores` are the model's scores for them.
    """
    df = nodes[["time_step", *cols]].copy()
    df["score"] = scores
    train = df[df["time_step"] <= train_last_step]
    train_steps = sorted(train["time_step"].unique())

    # Calibrate: each training step against the rest of the training period.
    loo = [mean_feature_psi(train[train["time_step"] != s], train[train["time_step"] == s], cols) for s in train_steps]
    threshold = float(np.mean(loo) + k * np.std(loo))

    rows = []
    for s, g in df.groupby("time_step"):
        is_train = s <= train_last_step
        value = loo[train_steps.index(s)] if is_train else mean_feature_psi(train, g, cols)
        rows.append(
            {
                "time_step": int(s),
                "period": "train" if is_train else "test",
                "n_transactions": len(g),
                "feature_psi": value,
                "flag_rate": float((g["score"] >= flag_threshold).mean()),
                "alert": bool(not is_train and value > threshold),
            }
        )
    table = pd.DataFrame(rows)
    alerts = table[table["alert"]]
    first = int(alerts["time_step"].min()) if len(alerts) else None
    false_alarms = int((alerts["time_step"] < known_break).sum()) if known_break is not None else 0
    return DriftReport(table=table, threshold=threshold, first_alert_step=first, false_alarms_before=false_alarms)


def top_features(model, cols: list[str], n: int = 10) -> list[str]:
    """Most important features of a fitted tree model (gain for XGBoost, impurity otherwise)."""
    if hasattr(model, "get_booster"):
        gain = model.get_booster().get_score(importance_type="gain")
        ranked = sorted(cols, key=lambda c: gain.get(c, 0.0), reverse=True)
    else:
        ranked = [c for _, c in sorted(zip(model.feature_importances_, cols, strict=True), reverse=True)]
    return ranked[:n]
