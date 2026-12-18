"""Load the Elliptic Bitcoin dataset, or generate a synthetic stand-in with the same schema.

Elliptic files (download from Kaggle, "Elliptic Data Set", into data/raw/):
  elliptic_txs_features.csv   no header: txId, time_step, 165 features (93 local + 72 aggregated)
  elliptic_txs_classes.csv    header: txId,class   class in {"1" illicit, "2" licit, "unknown"}
  elliptic_txs_edgelist.csv   header: txId1,txId2  (directed payment flows)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_LOCAL = 93
N_AGG = 72
LOCAL_COLS = [f"local_{i}" for i in range(N_LOCAL)]
AGG_COLS = [f"agg_{i}" for i in range(N_AGG)]
FEATURE_COLS = LOCAL_COLS + AGG_COLS


@dataclass
class Dataset:
    """nodes: txId, time_step, features..., label (1 illicit, 0 licit, -1 unknown). edges: src, dst."""

    nodes: pd.DataFrame
    edges: pd.DataFrame
    source: str


def load_elliptic(raw_dir: str | Path) -> Dataset:
    raw = Path(raw_dir)
    feats = pd.read_csv(raw / "elliptic_txs_features.csv", header=None)
    feats.columns = ["txId", "time_step", *FEATURE_COLS]
    classes = pd.read_csv(raw / "elliptic_txs_classes.csv")
    classes["label"] = classes["class"].astype(str).map({"1": 1, "2": 0}).fillna(-1).astype(int)
    nodes = feats.merge(classes[["txId", "label"]], on="txId", how="left")
    nodes["label"] = nodes["label"].fillna(-1).astype(int)
    edges = pd.read_csv(raw / "elliptic_txs_edgelist.csv")
    edges.columns = ["src", "dst"]
    return Dataset(nodes=nodes, edges=edges, source="elliptic")


def make_synthetic(
    n_steps: int = 49,
    nodes_per_step: int = 250,
    illicit_rate: float = 0.1,
    labelled_rate: float = 0.3,
    shift_after: int = 43,
    seed: int = 7,
) -> Dataset:
    """Synthetic data with Elliptic's schema, for tests and CI only. Its numbers mean nothing.

    Illicit nodes differ in a few features and link to each other more often (homophily).
    After `shift_after`, the illicit pattern changes, to exercise drift reporting.
    """
    rng = np.random.default_rng(seed)
    rows, edge_rows, tx = [], [], 0
    for step in range(1, n_steps + 1):
        ids = np.arange(tx, tx + nodes_per_step)
        tx += nodes_per_step
        is_illicit = rng.random(nodes_per_step) < illicit_rate
        x = rng.normal(0, 1, size=(nodes_per_step, N_LOCAL + N_AGG))
        signal_cols = [0, 3, 7, 12, 40] if step <= shift_after else [20, 25, 60]
        x[np.ix_(is_illicit, signal_cols)] += 1.6
        labelled = rng.random(nodes_per_step) < labelled_rate
        label = np.where(labelled, is_illicit.astype(int), -1)
        for i, node in enumerate(ids):
            rows.append([node, step, *x[i], label[i]])
        for i, node in enumerate(ids):
            k = rng.poisson(2) + 1
            pool = ids[is_illicit] if (is_illicit[i] and rng.random() < 0.6) else ids
            for dst in rng.choice(pool, size=min(k, len(pool)), replace=False):
                if dst != node:
                    edge_rows.append([node, dst])
    nodes = pd.DataFrame(rows, columns=["txId", "time_step", *FEATURE_COLS, "label"])
    nodes["txId"] = nodes["txId"].astype(int)
    nodes["time_step"] = nodes["time_step"].astype(int)
    nodes["label"] = nodes["label"].astype(int)
    edges = pd.DataFrame(edge_rows, columns=["src", "dst"]).astype(int)
    return Dataset(nodes=nodes, edges=edges, source="synthetic")


def load(raw_dir: str | Path | None) -> Dataset:
    """Real data if the three Elliptic files exist in raw_dir, otherwise synthetic."""
    if raw_dir is not None and (Path(raw_dir) / "elliptic_txs_features.csv").exists():
        return load_elliptic(raw_dir)
    return make_synthetic()
