"""Freeze tool outputs for the learning loop (run once, on the machine with the Elliptic data).

    python scripts/export_episodes.py --raw-dir data/raw --n-train 300

Splits, fixed before any training:
- eval:  the 20 highest-risk transactions, the same ones every model in the README was scored on.
- dev:   the next 30 of the original 50.
- train: new test-period transactions the agent has never seen, explained here with the saved
         XGBoost model (SHAP), stratified by risk level so the model also learns medium and low cases.
Writes learning/episodes.jsonl. It contains derived values only (risk scores, anonymised feature
values, neighbour scores), not the raw dataset; keep it out of git all the same (see .gitignore).
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from cryptoaml.agent.runner import investigation_ids, load_context
from cryptoaml.agent.schema import HIGH_RISK, MEDIUM_RISK
from cryptoaml.learning.episodes import freeze


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p.add_argument("--n-train", type=int, default=300)
    p.add_argument("--out", type=Path, default=Path("learning/episodes.jsonl"))
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    import xgboost as xgb

    from cryptoaml.data import AGG_COLS, LOCAL_COLS, load
    from cryptoaml.explain import Explainer
    from cryptoaml.features import GRAPH_COLS, add_graph_features
    from cryptoaml.models import TRAIN_LAST_STEP

    ctx = load_context(args.artifacts)
    held_out = investigation_ids(ctx, 50)
    eval_ids, dev_ids = held_out[:20], held_out[20:50]

    cols = LOCAL_COLS + AGG_COLS + GRAPH_COLS
    df = add_graph_features(load(args.raw_dir))
    model = xgb.XGBClassifier()
    model.load_model(str(args.artifacts / "model.json"))
    scored = ctx.scored.set_index("txId")["risk_score"]
    test = df[(df["time_step"] > TRAIN_LAST_STEP) & (~df["txId"].isin(held_out))].copy()
    test["risk_score"] = test["txId"].map(scored)

    rng = random.Random(args.seed)
    high = test[test["risk_score"] >= HIGH_RISK]
    medium = test[(test["risk_score"] >= MEDIUM_RISK) & (test["risk_score"] < HIGH_RISK)]
    low = test[test["risk_score"] < MEDIUM_RISK]
    quota = {"high": args.n_train // 2, "medium": args.n_train // 4, "low": args.n_train - 3 * (args.n_train // 4)}
    picked = []
    for name, part in (("high", high), ("medium", medium), ("low", low)):
        ids = part["txId"].tolist()
        rng.shuffle(ids)
        picked += ids[: quota[name] * 2]  # extra, because some rows have no positive SHAP reason
    rows = test.set_index("txId").loc[picked].reset_index()
    explained = dict(zip(rows["txId"].astype(int), Explainer(model, cols).reasons(rows), strict=True))

    chosen, counts = [], {"high": 0, "medium": 0, "low": 0}
    for t in picked:
        s = float(scored[t])
        level = "high" if s >= HIGH_RISK else "medium" if s >= MEDIUM_RISK else "low"
        if explained.get(int(t)) and counts[level] < quota[level]:
            chosen.append(int(t))
            counts[level] += 1
    ctx.reasons.update({t: explained[t] for t in chosen})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for split, ids in (("eval", eval_ids), ("dev", dev_ids), ("train", chosen)):
            for t in ids:
                f.write(json.dumps(freeze(ctx, t, split)) + "\n")
    print(f"wrote {args.out}: eval {len(eval_ids)}, dev {len(dev_ids)}, train {len(chosen)} {counts}")


if __name__ == "__main__":
    main()
