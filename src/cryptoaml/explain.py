"""Per-transaction reason codes from SHAP values."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


class Explainer:
    def __init__(self, model: object, feature_names: list[str]) -> None:
        self.feature_names = feature_names
        self._explainer = shap.TreeExplainer(model)

    def reasons(self, x: pd.DataFrame, top_k: int = 5) -> list[list[dict[str, float | str]]]:
        """For each row, the top_k features pushing the score towards illicit, with their values."""
        values = self._explainer.shap_values(x[self.feature_names])
        if isinstance(values, list):  # some model types return one array per class
            values = values[1]
        values = np.asarray(values)
        out = []
        for i in range(values.shape[0]):
            order = np.argsort(-values[i])[:top_k]
            out.append(
                [
                    {
                        "feature": self.feature_names[j],
                        "value": float(x.iloc[i][self.feature_names[j]]),
                        "shap": float(values[i, j]),
                    }
                    for j in order
                    if values[i, j] > 0
                ]
            )
        return out
