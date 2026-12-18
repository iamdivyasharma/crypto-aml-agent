"""Graph features from the transaction network.

Only structure and neighbours' raw features are used, never neighbours' labels,
so no label information leaks from test into train.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd

from cryptoaml.data import LOCAL_COLS, Dataset

# Local features whose neighbour averages are added.
NEIGHBOUR_FEATURES = LOCAL_COLS[:10]

GRAPH_COLS = [
    "in_degree",
    "out_degree",
    "pagerank",
    "clustering",
    *[f"nbr_mean_{c}" for c in NEIGHBOUR_FEATURES],
]


def graph_features(ds: Dataset) -> pd.DataFrame:
    """One row per txId. Vectorised, so it runs on the full Elliptic graph (~200K nodes) in seconds."""
    nodes = ds.nodes[["txId", "time_step", *NEIGHBOUR_FEATURES]]
    edges = ds.edges
    out = pd.DataFrame({"txId": nodes["txId"]})
    out["in_degree"] = out["txId"].map(edges["dst"].value_counts()).fillna(0).astype(int)
    out["out_degree"] = out["txId"].map(edges["src"].value_counts()).fillna(0).astype(int)

    # Elliptic has no edges across time steps, so PageRank and clustering are per step.
    step_of = dict(zip(nodes["txId"], nodes["time_step"], strict=True))
    e = edges.assign(step=edges["src"].map(step_of))
    pagerank, clustering = {}, {}
    for step, ids in nodes.groupby("time_step")["txId"]:
        g = nx.DiGraph()
        g.add_nodes_from(ids)
        se = e[e["step"] == step]
        g.add_edges_from(zip(se["src"], se["dst"], strict=True))
        if g.number_of_edges():
            pagerank.update(nx.pagerank(g, alpha=0.85, max_iter=200))
        clustering.update(nx.clustering(g.to_undirected()))
    out["pagerank"] = out["txId"].map(pagerank).fillna(0.0)
    out["clustering"] = out["txId"].map(clustering).fillna(0.0)

    # Mean of neighbours' raw features (both directions).
    both = pd.concat(
        [edges.rename(columns={"src": "node", "dst": "nbr"}), edges.rename(columns={"dst": "node", "src": "nbr"})],
        ignore_index=True,
    )
    feats = nodes.set_index("txId")[NEIGHBOUR_FEATURES]
    joined = both.join(feats, on="nbr").dropna()
    nbr_mean = joined.groupby("node")[NEIGHBOUR_FEATURES].mean()
    nbr_mean.columns = [f"nbr_mean_{c}" for c in NEIGHBOUR_FEATURES]
    out = out.join(nbr_mean, on="txId").fillna(0.0)
    return out


def add_graph_features(ds: Dataset) -> pd.DataFrame:
    return ds.nodes.merge(graph_features(ds), on="txId", how="left")
