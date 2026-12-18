import itertools

import numpy as np
import pytest

from cryptoaml.agent.agent import OfflineAgent
from cryptoaml.agent.evaluate_agent import check_report
from cryptoaml.agent.schema import Evidence, InvestigationReport
from cryptoaml.agent.tools import InvestigationContext
from cryptoaml.data import make_synthetic
from cryptoaml.evaluate import classification_report, precision_at_k
from cryptoaml.features import GRAPH_COLS, add_graph_features
from cryptoaml.models import pick_threshold_by_budget, temporal_split


@pytest.fixture(scope="module")
def df():
    ds = make_synthetic(n_steps=10, nodes_per_step=60, shift_after=8)
    return ds, add_graph_features(ds)


def test_synthetic_schema(df):
    ds, _ = df
    assert {"txId", "time_step", "label"} <= set(ds.nodes.columns)
    assert set(ds.nodes["label"].unique()) <= {-1, 0, 1}


def test_graph_features_present_and_no_label_column_used(df):
    _, full = df
    assert all(c in full.columns for c in GRAPH_COLS)
    assert not any("label" in c for c in GRAPH_COLS)


def test_temporal_split_has_no_overlap(df):
    _, full = df
    s = temporal_split(full, train_last_step=6)
    assert s.train["time_step"].max() < s.test["time_step"].min()
    assert (s.train["label"] >= 0).all() and (s.test["label"] >= 0).all()


def test_precision_at_k():
    y = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.1])
    assert precision_at_k(y, scores, 2) == 0.5


def test_budget_threshold_flags_expected_share():
    scores = np.linspace(0, 1, 1000)
    t = pick_threshold_by_budget(scores, 0.05)
    assert abs((scores >= t).mean() - 0.05) < 0.01


def test_report_metrics_keys():
    y = np.array([0, 0, 1, 1])
    r = classification_report(y, np.array([0.1, 0.4, 0.6, 0.9]))
    assert r["illicit_f1"] == 1.0 and "pr_auc" in r


def _ctx(full):
    scored = full.assign(risk_score=np.linspace(0, 1, len(full)))[["txId", "time_step", "risk_score", *GRAPH_COLS]]
    top = int(scored.sort_values("risk_score").iloc[-1]["txId"])
    reasons = {top: [{"feature": "local_0", "value": 1.234, "shap": 0.5}]}
    return InvestigationContext(scored=scored, edges=df_edges(full), reasons=reasons), top


def df_edges(full):
    # Edges among the scored nodes: link consecutive ids within each step.
    import pandas as pd

    rows = []
    for _, g in full.groupby("time_step"):
        ids = g["txId"].tolist()
        rows += list(itertools.pairwise(ids))
    return pd.DataFrame(rows, columns=["src", "dst"])


def test_offline_agent_reports_pass_all_checks(df):
    _, full = df
    ctx, top = _ctx(full)
    result = OfflineAgent(ctx).run(top)
    check = check_report(ctx, top, result.report)
    assert check.passed, check
    assert check.cites_top_reason


def test_checker_catches_invented_number(df):
    _, full = df
    ctx, top = _ctx(full)
    good = OfflineAgent(ctx).run(top).report
    bad = good.model_copy(
        update={
            "evidence": [
                Evidence(claim="Score is 0.99", source_tool="get_transaction", field="risk_score", value=0.99)
            ],
            "summary": "Transaction looks risky at 0.99.",
        }
    )
    check = check_report(ctx, top, bad)
    assert not check.evidence_grounded
    assert not check.summary_numbers_grounded
    assert not check.passed


def test_checker_catches_wrong_level(df):
    _, full = df
    ctx, top = _ctx(full)
    good = OfflineAgent(ctx).run(top).report
    bad = InvestigationReport(**(good.model_dump() | {"risk_level": "low", "recommended_action": "close"}))
    check = check_report(ctx, top, bad)
    assert not check.level_consistent


def test_sign_propagation_shapes_and_mean():
    import pandas as pd

    from cryptoaml.gnn import propagate

    nodes = pd.DataFrame({"txId": [10, 11, 12], "f": [1.0, 3.0, 5.0]})
    edges = pd.DataFrame({"src": [10, 11], "dst": [11, 12]})
    out = propagate(nodes, edges, ["f"], hops=1)
    assert list(out.columns) == ["f", "hop1_f"]
    # node 11's neighbours are 10 and 12 -> mean 3.0; node 10's only neighbour is 11 -> 3.0
    assert out["hop1_f"].tolist() == [3.0, 3.0, 3.0]


def test_oversample_balances_classes():
    import pandas as pd

    from cryptoaml.gnn import oversample_minority

    x = pd.DataFrame({"a": range(10)})
    y = np.array([1, 1] + [0] * 8)
    xb, yb = oversample_minority(x, y)
    assert (yb == 1).sum() == (yb == 0).sum() == 8
    assert len(xb) == len(yb)


def test_psi_zero_for_same_and_large_for_shift():
    from cryptoaml.drift import psi

    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, a) < 1e-6
    assert psi(a, rng.normal(size=5000)) < 0.05
    assert psi(a, rng.normal(loc=2.0, size=5000)) > 1.0


def test_monitor_alerts_on_shifted_step_only():
    import pandas as pd

    from cryptoaml.drift import monitor

    rng = np.random.default_rng(1)
    frames = []
    for step in range(1, 13):
        loc = 3.0 if step >= 11 else 0.0
        frames.append(pd.DataFrame({"time_step": step, "f": rng.normal(loc=loc, size=400)}))
    nodes = pd.concat(frames, ignore_index=True)
    rep = monitor(nodes, np.zeros(len(nodes)), ["f"], train_last_step=8, flag_threshold=0.5, known_break=11)
    assert rep.first_alert_step == 11
    assert rep.false_alarms_before == 0


def test_rolling_uses_only_past_labels():
    from cryptoaml.data import FEATURE_COLS, make_synthetic
    from cryptoaml.rolling import rolling_f1

    ds = make_synthetic(n_steps=12, nodes_per_step=120, shift_after=10)
    labelled = ds.nodes[ds.nodes["label"] >= 0]
    out = rolling_f1(labelled, FEATURE_COLS[:20], [10, 11, 12], label_delay=1)
    assert list(out["train_steps_up_to"]) == [8, 9, 10]
    assert out["f1_rolling"].between(0, 1).all()


def test_budget_flags_respects_budget_and_split():
    from cryptoaml.anomaly import budget_flags

    clf = np.arange(100, dtype=float)  # classifier prefers high indices
    anom = np.arange(100, dtype=float)[::-1]  # anomaly prefers low indices
    flags = budget_flags(clf, anom, budget=0.1, anomaly_share=0.3)
    assert flags.sum() == 10
    assert flags[93:].all() and flags[:3].all()
