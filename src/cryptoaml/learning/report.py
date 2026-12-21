"""Compare models on held-out transactions and decide whether the trained model is promoted.

    python -m cryptoaml.learning.report --runs runs/learning --baseline student --candidate dpo

Promotion gate (the release rule for a self-improving system): the candidate must pass more
held-out reports than the current model, and no individual check may get worse by more than one
report. A model that learned to game one check at the cost of another is not promoted.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from cryptoaml.learning.reward import CHECKS


def load_eval(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    return {"n": n, "passed": sum(r["passed"] for r in rows),
            "checks": {c: sum(r["checks"][c] for r in rows) for c in CHECKS}}


def gate(base: dict[str, Any], cand: dict[str, Any], tolerance: int = 1) -> dict[str, Any]:
    regressions = {c: (base["checks"][c], cand["checks"][c]) for c in CHECKS
                   if cand["checks"][c] < base["checks"][c] - tolerance}
    promote = cand["passed"] > base["passed"] and not regressions
    return {"promote": promote, "passed": (base["passed"], cand["passed"]), "regressed_checks": regressions}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs/learning"))
    p.add_argument("--split", default="eval")
    p.add_argument("--baseline", default="student")
    p.add_argument("--candidate", default="dpo")
    args = p.parse_args()

    results = {}
    for f in sorted(args.runs.glob(f"greedy_{args.split}_*.jsonl")):
        role = f.stem.split(f"greedy_{args.split}_", 1)[1]
        meta_path = f.with_suffix(".meta.json")
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        results[role] = {**summarise(load_eval(f)), "output_tokens_per_s": meta.get("output_tokens_per_s")}

    order = [r for r in ("student", "sft", "dpo", "teacher") if r in results] + \
            [r for r in results if r not in ("student", "sft", "dpo", "teacher")]
    head = "| Model | Passes all checks | " + " | ".join(CHECKS[1:]) + " | Output tokens/s |"
    print(head)
    print("|" + " --- |" * (len(CHECKS) + 2))
    for r in order:
        s = results[r]
        cells = " | ".join(f"{s['checks'][c]}/{s['n']}" for c in CHECKS[1:])
        print(f"| {r} | **{s['passed']}/{s['n']}** | {cells} | {s['output_tokens_per_s'] or ''} |")

    out = {"split": args.split, "results": results}
    if args.baseline in results and args.candidate in results:
        out["gate"] = gate(results[args.baseline], results[args.candidate])
        print(f"\nGate ({args.candidate} vs {args.baseline}): {json.dumps(out['gate'])}")
    (args.runs / f"learning_results_{args.split}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
