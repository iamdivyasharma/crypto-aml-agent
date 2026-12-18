"""Rolling retraining: does retraining on newer labels fix the post-break collapse?

For each test step t, train on every labelled step before t - label_delay, then score step t.
With label_delay=0 the model has labels up to step t-1: the best case. Real investigations take
weeks to confirm a case, so label_delay > 0 is the realistic setting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from cryptoaml.models import build_models


def rolling_f1(
    labelled: pd.DataFrame,
    cols: list[str],
    test_steps: list[int],
    label_delay: int = 0,
    threshold: float = 0.5,
) -> pd.DataFrame:
    rows = []
    for t in test_steps:
        train = labelled[labelled["time_step"] < t - label_delay]
        test = labelled[labelled["time_step"] == t]
        y_tr, y_te = train["label"].to_numpy(), test["label"].to_numpy()
        if len(test) == 0 or y_tr.sum() == 0:
            continue
        pos_weight = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))
        model = build_models(pos_weight)["xgboost"]
        model.fit(train[cols], y_tr)
        pred = (model.predict_proba(test[cols])[:, 1] >= threshold).astype(int)
        rows.append(
            {
                "time_step": int(t),
                "train_steps_up_to": int(t - label_delay - 1),
                "illicit": int(y_te.sum()),
                "f1_rolling": float(f1_score(y_te, pred, zero_division=0)),
                "tp": int(((pred == 1) & (y_te == 1)).sum()),
                "fp": int(((pred == 1) & (y_te == 0)).sum()),
                "fn": int(((pred == 0) & (y_te == 1)).sum()),
            }
        )
    return pd.DataFrame(rows)


def pooled_f1(table: pd.DataFrame) -> float:
    tp, fp, fn = table["tp"].sum(), table["fp"].sum(), table["fn"].sum()
    return float(2 * tp / max(1, 2 * tp + fp + fn))


def static_counts(test: pd.DataFrame, scores: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    """Per-step confusion counts for the frozen model, in the same shape as rolling_f1."""
    t = test[["time_step", "label"]].assign(pred=(scores >= threshold).astype(int))
    g = t.groupby("time_step")
    out = pd.DataFrame(
        {
            "tp": g.apply(lambda d: int(((d.pred == 1) & (d.label == 1)).sum()), include_groups=False),
            "fp": g.apply(lambda d: int(((d.pred == 1) & (d.label == 0)).sum()), include_groups=False),
            "fn": g.apply(lambda d: int(((d.pred == 0) & (d.label == 1)).sum()), include_groups=False),
        }
    ).reset_index()
    out["f1_static"] = 2 * out.tp / (2 * out.tp + out.fp + out.fn).clip(lower=1)
    return out
