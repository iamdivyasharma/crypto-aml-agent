"""SIGN-style graph neural network: precomputed neighbour aggregation + MLP.

SIGN (Frasca et al., 2020, "SIGN: Scalable Inception Graph Neural Networks") moves message
passing out of training: features are averaged over 1-hop, 2-hop, ... neighbourhoods once,
then a plain MLP learns from the concatenation [X, AX, A^2 X]. It scales to large graphs,
trains on CPU, and is a strong baseline before end-to-end models such as GraphSAGE or GAT.

Aggregation uses neighbours' features, never their labels. Elliptic has no edges across time
steps, so a training node (steps 1-34) only ever aggregates nodes from its own step.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def mean_adjacency(tx_ids: np.ndarray, edges: pd.DataFrame) -> sp.csr_matrix:
    """Row-normalised undirected adjacency (mean aggregator), aligned to tx_ids order."""
    index = pd.Series(np.arange(len(tx_ids)), index=tx_ids)
    src = index.reindex(edges["src"]).to_numpy()
    dst = index.reindex(edges["dst"]).to_numpy()
    keep = ~(np.isnan(src) | np.isnan(dst))
    src, dst = src[keep].astype(int), dst[keep].astype(int)
    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    a = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(tx_ids), len(tx_ids)))
    a.data[:] = 1.0  # collapse duplicate edges
    deg = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
    return sp.diags(inv) @ a


def propagate(nodes: pd.DataFrame, edges: pd.DataFrame, cols: list[str], hops: int = 2) -> pd.DataFrame:
    """Return [X, AX, ..., A^hops X] as one DataFrame indexed like `nodes`."""
    x = nodes[cols].to_numpy(dtype=np.float64)
    a = mean_adjacency(nodes["txId"].to_numpy(), edges)
    blocks, names, cur = [x], list(cols), x
    for h in range(1, hops + 1):
        cur = a @ cur
        blocks.append(cur)
        names += [f"hop{h}_{c}" for c in cols]
    return pd.DataFrame(np.hstack(blocks), columns=names, index=nodes.index)


def build_sign_mlp(seed: int = 42) -> object:
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(256, 64),
            alpha=1e-4,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=seed,
        ),
    )


def oversample_minority(x: pd.DataFrame, y: np.ndarray, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Duplicate positive rows until classes are balanced (MLPClassifier has no class weights)."""
    rng = np.random.default_rng(seed)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(pos) >= len(neg):
        return x, y
    extra = rng.choice(pos, size=len(neg) - len(pos), replace=True)
    idx = np.concatenate([np.arange(len(y)), extra])
    rng.shuffle(idx)
    return x.iloc[idx], y[idx]
