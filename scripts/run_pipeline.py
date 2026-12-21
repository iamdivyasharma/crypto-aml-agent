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
from cryptoaml.agent.runner import investigate
from cryptoaml.agent.tools import InvestigationContext
from cryptoaml.anomaly import anomaly_scores, budget_flags, fit_anomaly, recall_by_period
from cryptoaml.data import AGG_COLS, LOCAL_COLS, load
from cryptoaml.drift import monitor, top_features
from cryptoaml.evaluate import classification_report, f1_by_time_step
from cryptoaml.explain import Explainer
from cryptoaml.features import GRAPH_COLS, add_graph_features
from cryptoaml.gnn import build_sign_mlp, oversample_minority, propagate
from cryptoaml.models import TRAIN_LAST_STEP, build_models, pick_threshold_by_budget, temporal_split
from cryptoaml.rolling import pooled_f1, rolling_f1, static_counts
from cryptoaml.tracking import headline_metrics, log_run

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
    ap.add_argument("--known-break", type=int, default=43, help="time step of the known market shutdown")
    ap.add_argument("--label-delay", type=int, default=0, help="steps before labels arrive, for rolling retraining")
    ap.add_argument("--skip-rolling", action="store_true", help="skip the rolling-retraining experiment (slow)")
    ap.add_argument("--track", action="store_true", help="log params, metrics and reports to MLflow")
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

    # Drift monitor: label-free, on every transaction in each step (labelled or not).
    all_scores = final_model.predict_proba(df[final_cols])[:, 1]
    drift_cols = top_features(final_model, final_cols, n=10)
    drift = monitor(df, all_scores, drift_cols, TRAIN_LAST_STEP, budget_threshold, known_break=args.known_break)
    drift.table.to_csv(reports / "drift_by_time_step.csv", index=False)
    print(
        f"drift: threshold={drift.threshold:.3f} first alert at step {drift.first_alert_step}, "
        f"false alarms before step {args.known_break}: {drift.false_alarms_before}"
    )

    # Rolling retraining vs the frozen model, per test step.
    static = static_counts(split.test, final_scores)
    rolling_summary = None
    if not args.skip_rolling:
        labelled = df[df["label"] >= 0]
        test_steps = sorted(split.test["time_step"].unique())
        roll = rolling_f1(labelled, final_cols, test_steps, label_delay=args.label_delay)
        comp = static[["time_step", "f1_static"]].merge(roll, on="time_step")
        comp.to_csv(reports / "rolling_by_time_step.csv", index=False)
        after = comp["time_step"] >= args.known_break
        rolling_summary = {
            "label_delay": args.label_delay,
            "f1_static_all": pooled_f1(static),
            "f1_rolling_all": pooled_f1(roll),
            "f1_static_after_break": pooled_f1(static[static["time_step"] >= args.known_break]),
            "f1_rolling_after_break": pooled_f1(roll[after]),
            "by_step": comp.to_dict(orient="records"),
        }
        print(
            f"rolling: F1 static {rolling_summary['f1_static_all']:.3f} -> rolling {rolling_summary['f1_rolling_all']:.3f}; "
            f"after break {rolling_summary['f1_static_after_break']:.3f} -> {rolling_summary['f1_rolling_after_break']:.3f}"
        )

    # Anomaly safety net: same analyst budget, part of it given to the most unusual transactions.
    iso = fit_anomaly(df.loc[df["time_step"] <= TRAIN_LAST_STEP, final_cols])
    test_anom = anomaly_scores(iso, split.test[final_cols])
    anomaly_rows = []
    for share in (0.0, 0.1, 0.2, 0.3):
        flags = budget_flags(final_scores, test_anom, args.review_rate, share)
        anomaly_rows.append({"anomaly_share": share, **recall_by_period(split.test, flags, args.known_break)})
    for r in anomaly_rows:
        print(
            f"anomaly share {r['anomaly_share']:.0%}: recall before {r['recall_before_break']:.3f} "
            f"after {r['recall_after_break']:.3f} precision all {r['precision_all']:.3f}"
        )

    # Score every transaction (labelled or not) for the API and the agent.
    df["risk_score"] = all_scores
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
    agent_summary = investigate(agent, ctx, [int(t) for t in to_investigate["txId"]], reports)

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
        "drift": {
            "features": drift_cols,
            "psi_threshold": drift.threshold,
            "first_alert_step": drift.first_alert_step,
            "known_break": args.known_break,
            "false_alarms_before_break": drift.false_alarms_before,
            "by_step": drift.table.to_dict(orient="records"),
        },
        "rolling": rolling_summary,
        "anomaly": {"review_rate": args.review_rate, "rows": anomaly_rows},
        "agent": agent_summary,
        "runtime_s": round(time.perf_counter() - t0, 1),
    }
    (reports / "results.json").write_text(json.dumps(results_json, indent=2))
    (reports / "results.md").write_text(render_markdown(results_json, by_step))
    run_id = log_run(
        f"{FINAL_MODEL[0]}-{ds.source}",
        {"data": ds.source, "final_model": FINAL_MODEL[0], "features": FINAL_MODEL[1], "review_rate": args.review_rate,
         "label_delay": args.label_delay, "known_break": args.known_break},
        headline_metrics(results_json),
        [reports / "results.json", reports / "results.md", reports / "agent_eval.json"],
        enabled=args.track or None,
    )
    if run_id:
        print(f"MLflow run {run_id}")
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
        *render_drift(r),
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


def render_drift(r: dict) -> list[str]:
    d = r["drift"]
    test_rows = [x for x in d["by_step"] if x["period"] == "test"]
    out = [
        "## Drift monitor (label-free)",
        "",
        f"Mean PSI of the model's top {len(d['features'])} features vs the training period. Alert threshold "
        f"{d['psi_threshold']:.3f}, calibrated on training steps (leave-one-out mean + 3 sd).",
        "",
        f"First alert: step {d['first_alert_step']}. Known break: step {d['known_break']}. "
        f"False alarms before the break: {d['false_alarms_before_break']}.",
        "",
        "| Time step | Transactions | Feature PSI | Flag rate | Alert |",
        "| --- | --- | --- | --- | --- |",
        *[
            f"| {x['time_step']} | {x['n_transactions']} | {x['feature_psi']:.3f} | {x['flag_rate']:.1%} | "
            f"{'ALERT' if x['alert'] else ''} |"
            for x in test_rows
        ],
        "",
    ]
    ro = r.get("rolling")
    if ro:
        out += [
            f"## Rolling retraining (label delay {ro['label_delay']} steps)",
            "",
            f"Illicit F1 over all test steps: frozen {ro['f1_static_all']:.3f}, rolling {ro['f1_rolling_all']:.3f}. "
            f"From step {d['known_break']}: frozen {ro['f1_static_after_break']:.3f}, rolling {ro['f1_rolling_after_break']:.3f}.",
            "",
            "| Time step | Illicit | F1 frozen | F1 rolling |",
            "| --- | --- | --- | --- |",
            *[
                f"| {x['time_step']} | {x['illicit']} | {x['f1_static']:.3f} | {x['f1_rolling']:.3f} |"
                for x in ro["by_step"]
            ],
            "",
        ]
    an = r.get("anomaly")
    if an:
        out += [
            f"## Anomaly safety net (fixed budget: {an['review_rate']:.0%} of test transactions)",
            "",
            "Share of the review budget given to the most anomalous transactions the classifier did not flag.",
            "",
            "| Anomaly share | Recall before break | Recall after break | Precision before | Precision after | Precision all |",
            "| --- | --- | --- | --- | --- | --- |",
            *[
                f"| {x['anomaly_share']:.0%} | {x['recall_before_break']:.3f} | {x['recall_after_break']:.3f} | "
                f"{x['precision_before_break']:.3f} | {x['precision_after_break']:.3f} | {x['precision_all']:.3f} |"
                for x in an["rows"]
            ],
            "",
        ]
    return out


if __name__ == "__main__":
    np.random.seed(0)
    main()
