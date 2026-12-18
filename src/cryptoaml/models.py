"""Models, temporal split and threshold selection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

TRAIN_LAST_STEP = 34  # standard Elliptic split: train on steps 1-34, test on 35-49


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame


def temporal_split(df: pd.DataFrame, train_last_step: int = TRAIN_LAST_STEP) -> Split:
    """Labelled rows only. Time-based, so the test set is strictly later than training."""
    labelled = df[df["label"] >= 0]
    return Split(
        train=labelled[labelled["time_step"] <= train_last_step],
        test=labelled[labelled["time_step"] > train_last_step],
    )


def build_models(pos_weight: float, seed: int = 42) -> dict[str, object]:
    return {
        "logistic_regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        "xgboost": XGBClassifier(
            n_estimators=400,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            n_jobs=2,
            random_state=seed,
        ),
    }


def pick_threshold_by_budget(scores: np.ndarray, review_rate: float) -> float:
    """Threshold that flags the top `review_rate` share of transactions (an analyst review budget)."""
    if not 0 < review_rate < 1:
        raise ValueError("review_rate must be between 0 and 1")
    return float(np.quantile(scores, 1 - review_rate))
