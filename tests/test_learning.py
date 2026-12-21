"""Learning loop: frozen scoring equals live scoring, rewards order reports correctly, data and gate rules."""

import json

import pytest

from cryptoaml.agent.agent import OfflineAgent
from cryptoaml.agent.evaluate_agent import check_report
from cryptoaml.learning.data import build_dpo, build_sft
from cryptoaml.learning.episodes import FrozenContext, freeze, trajectory_messages
from cryptoaml.learning.report import gate
from cryptoaml.learning.reward import CHECKS, score


@pytest.fixture(scope="module")
def setup():
    import itertools

    import numpy as np
    import pandas as pd

    from cryptoaml.agent.tools import InvestigationContext
    from cryptoaml.data import make_synthetic
    from cryptoaml.features import GRAPH_COLS, add_graph_features

    full = add_graph_features(make_synthetic(n_steps=6, nodes_per_step=40, shift_after=5))
    scored = full.assign(risk_score=np.linspace(0, 1, len(full)))[["txId", "time_step", "risk_score", *GRAPH_COLS]]
    edges = pd.DataFrame([pair for _, g in full.groupby("time_step") for pair in itertools.pairwise(g["txId"].tolist())],
                         columns=["src", "dst"])
    ids = scored.sort_values("risk_score")["txId"].astype(int).tolist()[-10:]
    reasons = {t: [{"feature": "local_0", "value": 1.234, "shap": 0.5}] for t in ids}
    ctx = InvestigationContext(scored=scored, edges=edges, reasons=reasons)
    eps = [freeze(ctx, t, "train") for t in ids[:10]]
    return ctx, eps, FrozenContext(eps)


def test_frozen_scoring_matches_live(setup):
    ctx, eps, frozen = setup
    for e in eps:
        r = OfflineAgent(ctx).run(e["tx_id"])
        assert score(frozen, e["tx_id"], r.report.model_dump_json())["passed"] == check_report(ctx, e["tx_id"], r.report).passed


def test_reward_ranks_pass_over_near_miss_over_invalid(setup):
    ctx, eps, frozen = setup
    t = eps[0]["tx_id"]
    good = OfflineAgent(ctx).run(t).report.model_dump_json()
    bad = json.loads(good)
    bad["evidence"][0]["value"] = -1.0
    r_good, r_bad, r_invalid = score(frozen, t, good), score(frozen, t, json.dumps(bad)), score(frozen, t, "{oops")
    assert r_good["reward"] == 1.0 > r_bad["reward"] > r_invalid["reward"] == 0.0
    assert not r_bad["checks"]["evidence_grounded"]


def test_trajectory_has_three_tool_turns(setup):
    _, eps, _ = setup
    msgs = trajectory_messages(eps[0])
    assert [m["role"] for m in msgs] == ["system", "user"] + ["assistant", "tool"] * 3


def test_sft_and_dpo_data():
    def s(tx, role, text, passed, reward):
        return {"tx_id": tx, "role": role, "text": text, "passed": passed, "reward": reward}

    samples = [s(1, "student", "A", True, 1.0), s(1, "student", "B", False, 0.4), s(1, "student", "C", False, 0.1),
               s(1, "teacher", "T", True, 1.0), s(2, "student", "D", False, 0.3), s(2, "teacher", "E", True, 1.0)]
    sft = build_sft(samples)
    assert [r["completion"] for r in sft if r["tx_id"] == 1] == ["A", "T"]  # student's own pass first
    pairs = build_dpo(samples)
    p1 = [p for p in pairs if p["tx_id"] == 1]
    assert p1[0]["rejected"] == "B"  # near-miss first
    assert {p["chosen"] for p in pairs if p["tx_id"] == 2} == {"E"}  # teacher pass when the student has none


def test_gate_blocks_a_regression():
    base = {"passed": 3, "checks": dict.fromkeys(CHECKS, 15)}
    better = {"passed": 10, "checks": dict.fromkeys(CHECKS, 16)}
    gamed = {"passed": 10, "checks": {**dict.fromkeys(CHECKS, 18), "claims_consistent": 10}}
    assert gate(base, better)["promote"]
    assert not gate(base, gamed)["promote"]


def test_dpo_loss_prefers_chosen():
    torch = pytest.importorskip("torch")
    from cryptoaml.learning.train import dpo_loss

    ref = torch.tensor([-10.0]), torch.tensor([-10.0])
    good, _ = dpo_loss(torch.tensor([-8.0]), torch.tensor([-12.0]), *ref, beta=0.1)
    bad, _ = dpo_loss(torch.tensor([-12.0]), torch.tensor([-8.0]), *ref, beta=0.1)
    assert good < torch.log(torch.tensor(2.0)) < bad
