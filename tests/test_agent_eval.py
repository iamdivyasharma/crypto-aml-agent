import json
from types import SimpleNamespace

import numpy as np
import pytest

from cryptoaml.agent.agent import OfflineAgent, OpenAIAgent
from cryptoaml.agent.evaluate_agent import MISSING, check_report, resolve_path
from cryptoaml.agent.schema import Evidence
from cryptoaml.agent.tools import InvestigationContext
from cryptoaml.data import make_synthetic
from cryptoaml.features import GRAPH_COLS, add_graph_features


@pytest.fixture(scope="module")
def ctx_top():
    import itertools

    import pandas as pd

    full = add_graph_features(make_synthetic(n_steps=6, nodes_per_step=40, shift_after=5))
    scored = full.assign(risk_score=np.linspace(0, 1, len(full)))[["txId", "time_step", "risk_score", *GRAPH_COLS]]
    top = int(scored.sort_values("risk_score").iloc[-1]["txId"])
    edges = pd.DataFrame(
        [pair for _, g in full.groupby("time_step") for pair in itertools.pairwise(g["txId"].tolist())],
        columns=["src", "dst"],
    )
    reasons = {top: [{"feature": "local_0", "value": 1.234, "shap": 0.5}]}
    return InvestigationContext(scored=scored, edges=edges, reasons=reasons), top


def test_resolve_path():
    obj = {"a": 1, "b": [{"c": 2}, {"c": 3}], "d": {"e": [5]}}
    assert resolve_path(obj, "a") == 1
    assert resolve_path(obj, "b[1].c") == 3
    assert resolve_path(obj, "d.e[0]") == 5
    for bad in ("b[2].c", "x", "b.c", "a[0]", "b[0].c.d", "feature values", "top_reasons.feature.local_89.value"):
        assert resolve_path(obj, bad) is MISSING


def _with_evidence(ctx, top, *items):
    good = OfflineAgent(ctx).run(top).report
    return check_report(ctx, top, good.model_copy(update={"evidence": list(items)}))


def test_paths_into_lists_are_grounded(ctx_top):
    ctx, top = ctx_top
    nb = ctx.get_neighbours(top)
    c = _with_evidence(
        ctx,
        top,
        Evidence(claim="r", source_tool="get_transaction", field="top_reasons[0].value", value=1.234),
        Evidence(
            claim="n",
            source_tool="get_neighbours",
            field="neighbours[0].risk_score",
            value=nb["neighbours"][0]["risk_score"],
        ),
    )
    assert c.evidence_labels == ("ok", "ok") and c.evidence_grounded


def test_labels_name_the_failure(ctx_top):
    ctx, top = ctx_top
    c = _with_evidence(
        ctx,
        top,
        Evidence(claim="a", source_tool="get_transaction", field="risk_score", value=0.42),  # wrong value
        Evidence(claim="b", source_tool="get_neighbours", field="local_0", value=1.234),  # wrong tool
        Evidence(claim="c", source_tool="get_transaction", field="feature values", value=1.234),  # bad path
    )
    assert c.evidence_labels == ("value_mismatch", "wrong_tool", "bad_path")
    assert not c.evidence_grounded and not c.passed


def test_strict_mode_rejects_paths(ctx_top):
    ctx, top = ctx_top
    report = (
        OfflineAgent(ctx)
        .run(top)
        .report.model_copy(
            update={
                "evidence": [
                    Evidence(claim="r", source_tool="get_transaction", field="top_reasons[0].value", value=1.234)
                ]
            }
        )
    )
    assert check_report(ctx, top, report, allow_paths=True).evidence_grounded
    assert not check_report(ctx, top, report, allow_paths=False).evidence_grounded


class FakeClient:
    """Replays scripted chat completions: tool calls first, then final messages."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.seen.append(kwargs["messages"][-1])
        self.kwargs = [*getattr(self, "kwargs", []), kwargs]
        reply = self.replies.pop(0)
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
        if isinstance(reply, list):  # tool calls
            calls = [
                SimpleNamespace(id=f"c{i}", function=SimpleNamespace(name=n, arguments=json.dumps(a)))
                for i, (n, a) in enumerate(reply)
            ]
            msg = SimpleNamespace(
                tool_calls=calls,
                content=None,
                model_dump=lambda **_: {"role": "assistant", "content": None, "tool_calls": []},
            )
        else:
            msg = SimpleNamespace(tool_calls=None, content=reply)
        return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=msg)])


def test_llm_agent_repairs_invalid_json_once(ctx_top):
    ctx, top = ctx_top
    good = OfflineAgent(ctx).run(top).report.model_dump_json()
    client = FakeClient([[("get_transaction", {"tx_id": top})], '{"tx_id": "oops"}', good])
    agent = OpenAIAgent(ctx, model="fake", client=client)
    r = agent.run(top)
    assert r.report is not None and r.repairs == 1
    assert "not valid" in client.seen[-1]["content"]
    assert agent.name == "llm:fake:prompt-v2"
    assert check_report(ctx, top, r.report).passed


def test_llm_agent_gives_up_after_one_repair(ctx_top):
    ctx, top = ctx_top
    client = FakeClient(["not json", "still not json"])
    r = OpenAIAgent(ctx, model="fake", client=client).run(top)
    assert r.report is None and r.repairs == 1 and r.error.startswith("schema")


def test_bad_tool_arguments_return_errors_not_exceptions(ctx_top):
    ctx, top = ctx_top
    assert "error" in ctx.call("get_step_stats", {"time_step": "latest"})
    assert "error" in ctx.call("get_neighbours", {"tx_id": top, "depth": 2})
    assert "error" in ctx.call("get_everything", {})
    assert ctx.call("get_transaction", {"tx_id": str(top)})["tx_id"] == top  # numeric strings are fine


def test_agent_recovers_after_a_bad_tool_call(ctx_top):
    ctx, top = ctx_top
    good = OfflineAgent(ctx).run(top).report.model_dump_json()
    client = FakeClient([[("get_step_stats", {"time_step": "latest"})], good])
    r = OpenAIAgent(ctx, model="fake", client=client).run(top)
    assert r.report is not None
    assert r.tool_calls[0]["error"] and "whole numbers" in r.tool_calls[0]["error"]


def test_runner_resumes_without_losing_reports(ctx_top, tmp_path):
    from cryptoaml.agent.runner import investigate

    ctx, top = ctx_top
    others = [int(t) for t in ctx.scored["txId"].head(2)]
    ids = [top, *others]
    investigate(OfflineAgent(ctx), ctx, ids[:2], tmp_path)
    calls = []

    class Counting(OfflineAgent):
        def run(self, tx_id):
            calls.append(tx_id)
            return super().run(tx_id)

    summary = investigate(Counting(ctx), ctx, ids, tmp_path, resume=True)
    assert calls == ids[2:]
    assert summary["resumed_reports"] == 2 and summary["n_reports"] == 3
    assert len((tmp_path / "sample_reports.jsonl").read_text().splitlines()) == 3


def test_repair_turn_requests_structured_output_without_tools(ctx_top):
    ctx, top = ctx_top
    good = OfflineAgent(ctx).run(top).report.model_dump_json()
    client = FakeClient(['{"summary": 1.0}', good])
    r = OpenAIAgent(ctx, model="fake", client=client).run(top)
    assert r.report is not None
    first, repair = client.kwargs
    assert "tools" in first and "response_format" not in first
    assert "tools" not in repair and repair["response_format"]["type"] == "json_schema"


def test_unknown_time_step_is_an_error(ctx_top):
    ctx, _ = ctx_top
    assert "error" in ctx.get_step_stats(9999)
