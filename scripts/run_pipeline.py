"""End-to-end run: load data, build features, train and evaluate models, explain, investigate, evaluate agent.

Usage:
  python scripts/run_pipeline.py --raw-dir data/raw          # real Elliptic data
  python scripts/run_pipeline.py                              # synthetic data (smoke test only)

Writes reports/results.json, reports/results.md, reports/f1_by_time_step.csv,
reports/agent_eval.json, reports/sample_reports.jsonl and artifacts/ for the API.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cryptoaml.agent.agent import make_agent
from cryptoaml.agent.evaluate_agent import check_report, summarise
from cryptoaml.agent.tools import InvestigationContext
from cryptoaml.data import AGG_COLS, LOCAL_COLS, load
from cryptoaml.evaluate import classification_report, f1_by_time_step
from cryptoaml.explain import Explainer
from cryptoaml.features import GRAPH_COLS, add_graph_features
from cryptoaml.gnn import build_sign_mlp, oversample_minority, propagate
from cryptoaml.models import build_models, pick_threshold_by_budget, temporal_split

FEATURE_SETS = {
    "local": LOCAL_COLS,
    "local+agg": LOCAL_COLS + AGG_COLS,
    "local+agg+graph": LOCAL_COLS + AGG_COLS + GRAPH_COLS,
}
# Fixed before looking at test results, so the test set is never used to choose a model.
FINAL_MODEL = ("xgboost", "local+agg+graph")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--review-rate", type=float, default=0.05, help="share of test transactions analysts can review")
    ap.add_argument("--n-investigate", type=int, default=50)
    ap.add_argument("--reports", default="reports")
    ap.add_argument("--artifacts", default="artifacts")
    args = ap.parse_args()
    reports, artifacts = Path(args.reports), Path(args.artifacts)
    reports.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    ds = load(args.raw_dir)
    df = add_graph_features(ds)
    split = temporal_split(df)
    print(f"data={ds.source} nodes={len(df)} edges={len(ds.edges)} train={len(split.train)} test={len(split.test)}")

    y_tr, y_te = split.train["label"].to_numpy(), split.test["label"].to_numpy()
    pos_weight = float((y_tr == 0).sum() / max(1, (y_tr == 1).sum()))

    grid = []
    final_model, final_scores = None, None
    for fs_name, cols in FEATURE_SETS.items():
        for m_name, model in build_models(pos_weight).items():
            model.fit(split.train[cols], y_tr)
            scores = model.predict_proba(split.test[cols])[:, 1]
            row = {"model": m_name, "features": fs_name, **classification_report(y_te, scores)}
            grid.append(row)
            print(f"{m_name:20s} {fs_name:16s} F1={row['illicit_f1']:.3f} PR-AUC={row['pr_auc']:.3f}")
            if (m_name, fs_name) == FINAL_MODEL:
                final_model, final_scores = model, scores

    # Graph neural network (SIGN): 2-hop mean aggregation of all features, then an MLP.
    base_cols = LOCAL_COLS + AGG_COLS
    prop = propagate(df, ds.edges, base_cols, hops=2)
    x_tr, y_bal = oversample_minority(prop.loc[split.train.index], y_tr)
    sign = build_sign_mlp().fit(x_tr, y_bal)
    sign_scores = sign.predict_proba(prop.loc[split.test.index])[:, 1]
    row = {
        "model": "sign_gnn_mlp",
        "features": "local+agg, 2-hop aggregated",
        **classification_report(y_te, sign_scores),
    }
    grid.append(row)
    print(f"{'sign_gnn_mlp':20s} {'2-hop':16s} F1={row['illicit_f1']:.3f} PR-AUC={row['pr_auc']:.3f}")

    final_cols = FEATURE_SETS[FINAL_MODEL[1]]
    budget_threshold = pick_threshold_by_budget(final_scores, args.review_rate)
    at_budget = classification_report(y_te, final_scores, threshold=budget_threshold)
    by_step = f1_by_time_step(split.test, final_scores)
    by_step.to_csv(reports / "f1_by_time_step.csv", index=False)

    # Score every transaction (labelled or not) for the API and the agent.
    df["risk_score"] = final_model.predict_proba(df[final_cols])[:, 1]
    explainer = Explainer(final_model, final_cols)
    test_flagged = split.test.assign(risk_score=final_scores).sort_values("risk_score", ascending=False)
    to_investigate = test_flagged.head(args.n_investigate)
    reasons = dict(zip(to_investigate["txId"].astype(int), explainer.reasons(to_investigate), strict=True))

    scored = df[["txId", "time_step", "risk_score", *GRAPH_COLS]]
    scored.to_csv(artifacts / "scored.csv", index=False)
    ds.edges.to_csv(artifacts / "edges.csv", index=False)
    (artifacts / "reasons.json").write_text(json.dumps({str(k): v for k, v in reasons.items()}))
    final_model.save_model(str(artifacts / "model.json"))

    ctx = InvestigationContext(scored=scored, edges=ds.edges, reasons=reasons)
    agent = make_agent(ctx)
    results, checks = [], []
    with (reports / "sample_reports.jsonl").open("w") as f:
        for tx_id in to_investigate["txId"].astype(int):
            r = agent.run(int(tx_id))
            results.append(r)
            checks.append(check_report(ctx, int(tx_id), r.report))
            f.write(
                json.dumps(
                    {"tx_id": int(tx_id), "report": r.report.model_dump() if r.report else None, "error": r.error}
                )
                + "\n"
            )
    agent_summary = {"agent": agent.name, **summarise(checks, results)}
    (reports / "agent_eval.json").write_text(json.dumps(agent_summary, indent=2))

    results_json = {
        "data_source": ds.source,
        "n_nodes": len(df),
        "n_edges": len(ds.edges),
        "n_train_labelled": len(split.train),
        "n_test_labelled": len(split.test),
        "final_model": {"model": FINAL_MODEL[0], "features": FINAL_MODEL[1]},
        "grid": grid,
        "final_at_review_budget": {"review_rate": args.review_rate, "threshold": budget_threshold, **at_budget},
        "f1_by_time_step_min": float(by_step["f1"].min()),
        "f1_by_time_step_max": float(by_step["f1"].max()),
        "agent": agent_summary,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (reports / "results.json").write_text(json.dumps(results_json, indent=2))
    (reports / "results.md").write_text(render_markdown(results_json, by_step))
    print(json.dumps(agent_summary, indent=2))
    print(f"done in {results_json['runtime_s']} s -> {reports}/results.md")


def render_markdown(r: dict, by_step: pd.DataFrame) -> str:
    lines = [
        f"# Results ({r['data_source']} data)",
        "",
        ""
        if r["data_source"] == "elliptic"
        else "> Synthetic data: these numbers only show the pipeline runs. Run on the real Elliptic data for results.",
        "",
        f"Temporal split: train on time steps 1-34 ({r['n_train_labelled']:,} labelled), test on 35-49 ({r['n_test_labelled']:,} labelled).",
        "",
        "## Models (threshold 0.5)",
        "",
        "| Model | Features | Illicit precision | Illicit recall | Illicit F1 | PR-AUC | Precision @ top 5% |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for g in r["grid"]:
        lines.append(
            f"| {g['model']} | {g['features']} | {g['illicit_precision']:.3f} | {g['illicit_recall']:.3f} | "
            f"{g['illicit_f1']:.3f} | {g['pr_auc']:.3f} | {g['precision_at_top5pct']:.3f} |"
        )
    b = r["final_at_review_budget"]
    a = r["agent"]
    lines += [
        "",
        f"## Final model at an analyst review budget ({b['review_rate']:.0%} of test transactions)",
        "",
        f"Precision {b['illicit_precision']:.3f}, recall {b['illicit_recall']:.3f}, F1 {b['illicit_f1']:.3f} at threshold {b['threshold']:.3f}.",
        "",
        "## Illicit F1 by test time step",
        "",
        "| Time step | Labelled | Illicit | F1 |",
        "| --- | --- | --- | --- |",
        *[f"| {int(s.time_step)} | {int(s.n)} | {int(s.illicit)} | {s.f1:.3f} |" for s in by_step.itertuples()],
        "",
        f"## Investigation agent ({a.get('agent')}, {a.get('n_reports', 0)} top-risk test transactions)",
        "",
        "| Check | Pass rate |",
        "| --- | --- |",
        *[f"| {k.replace('_rate', '').replace('_', ' ')} | {v:.1%} |" for k, v in a.items() if k.endswith("_rate")],
        "",
        f"Mean latency {a.get('mean_latency_s', 0):.2f} s; mean tool calls {a.get('mean_tool_calls', 0):.1f}; "
        f"tokens in/out {a.get('total_input_tokens', 0):,}/{a.get('total_output_tokens', 0):,}.",
        "",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    np.random.seed(0)
    main()
