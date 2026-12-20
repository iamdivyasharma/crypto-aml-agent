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
    client = FakeClient([[("get_transaction", {"tx_id": top})], "not json", "still not json"])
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
    client = FakeClient([[("get_transaction", {"tx_id": top})], '{"summary": 1.0}', good])
    r = OpenAIAgent(ctx, model="fake", client=client).run(top)
    assert r.report is not None
    _, first, repair = client.kwargs
    assert "tools" in first and "response_format" not in first
    assert "tools" not in repair and repair["response_format"]["type"] == "json_schema"


def test_unknown_time_step_is_an_error(ctx_top):
    ctx, _ = ctx_top
    assert "error" in ctx.get_step_stats(9999)


def _with_summary(ctx, top, summary, checker="v2"):
    good = OfflineAgent(ctx).run(top).report
    return check_report(ctx, top, good.model_copy(update={"summary": summary}), checker=checker)


def test_checker_v2_ignores_digits_inside_feature_names(ctx_top):
    ctx, top = ctx_top
    text = "The strongest driver is local_0 with value 1.234."
    assert _with_summary(ctx, top, text).summary_numbers_grounded
    assert not _with_summary(ctx, top, text, checker="v1").summary_numbers_grounded  # the old false negative


def test_checker_v2_accepts_percentages_and_policy_threshold(ctx_top):
    ctx, top = ctx_top
    share = ctx.get_step_stats(ctx.get_transaction(top)["time_step"])["share_high_risk"]
    text = f"{share * 100:.2f}% of transactions in this step have a risk score of 0.8 or higher."
    assert _with_summary(ctx, top, text).summary_numbers_grounded


def test_checker_v2_still_rejects_invented_numbers(ctx_top):
    ctx, top = ctx_top
    share = ctx.get_step_stats(ctx.get_transaction(top)["time_step"])["share_high_risk"]
    wrong = round(share * 100 + 7.3, 1)
    assert not _with_summary(ctx, top, f"{wrong}% of transactions in this step are high risk.").summary_numbers_grounded


def test_checker_v2_counts_top_reason_cited_by_path(ctx_top):
    ctx, top = ctx_top
    item = Evidence(claim="Top reason value.", source_tool="get_transaction", field="top_reasons[0].value", value=1.234)
    good = OfflineAgent(ctx).run(top).report.model_copy(update={"evidence": [item]})
    assert check_report(ctx, top, good).cites_top_reason
    assert not check_report(ctx, top, good, checker="v1").cites_top_reason


def test_checker_v3_catches_claims_that_contradict_their_value():
    from cryptoaml.agent.evaluate_agent import claim_matches_value

    assert claim_matches_value("1 directly connected transactions are high risk.", 1)
    assert claim_matches_value("7.8% of transactions have a risk score >= 0.8", 0.0779)
    assert not claim_matches_value("2 of the neighbours are high risk", 1)
    assert not claim_matches_value("10% of transactions have a risk score >= 0.8", 0.0779)
    assert claim_matches_value("Strongest driver is local_52 with value -0.4882.", -0.4882)


def test_checker_v3_fails_a_report_v2_passes(ctx_top):
    ctx, top = ctx_top
    good = OfflineAgent(ctx).run(top).report
    first = good.evidence[0]
    wrong_claim = first.model_copy(update={"claim": f"Risk score is {first.value + 0.5:.2f}."})
    bad = good.model_copy(update={"evidence": [wrong_claim, *good.evidence[1:]]})
    assert check_report(ctx, top, bad, checker="v2").passed
    assert not check_report(ctx, top, bad, checker="v3").passed


def test_report_without_any_tool_call_is_rejected_not_repaired(ctx_top):
    ctx, top = ctx_top
    good = OfflineAgent(ctx).run(top).report.model_dump_json()
    client = FakeClient([good])
    res = OpenAIAgent(ctx, model="m", client=client).run(top)
    assert res.report is None and res.error.startswith("no tool calls")
    assert res.repairs == 0 and len(client.seen) == 1


def test_preflight_detects_missing_tool_support(ctx_top):
    ctx, _ = ctx_top
    assert not OpenAIAgent(ctx, model="m", client=FakeClient(["pong"])).supports_tool_calls()
    assert OpenAIAgent(ctx, model="m", client=FakeClient([[("ping", {})]])).supports_tool_calls()
