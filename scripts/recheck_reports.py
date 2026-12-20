"""Re-score saved reports with every checker version, and list what still fails.

    python scripts/recheck_reports.py reports/agent/qwen2.5_3b-instruct-q4_K_M-v2/sample_reports.jsonl

checker v1: the rules the first runs were scored with.
checker v2: fixes three checker false negatives found by reading reports by hand (digits inside
feature names, percentages and the documented 0.8 threshold, top reasons cited by path).
Reporting both keeps the change honest: the gap between them is the checker's error, and what
still fails under v2 is the model's.
checker v3: v2 plus a stricter rule found by reading reports that passed v2: each evidence claim
sentence must state the same number as its value ("2 of the neighbours" with value 1 now fails).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from cryptoaml.agent.evaluate_agent import check_report, unexplained_numbers
from cryptoaml.agent.runner import load_context
from cryptoaml.agent.schema import InvestigationReport

CHECKS = ["schema_valid", "score_matches_tool", "level_consistent", "action_consistent",
          "evidence_grounded", "cites_top_reason", "summary_numbers_grounded", "claims_consistent"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path)
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = p.parse_args()

    ctx = load_context(args.artifacts)
    rows = [json.loads(line) for line in args.reports.read_text().splitlines() if line.strip()]
    reports = [(r["tx_id"], InvestigationReport.model_validate(r["report"]) if r["report"] else None) for r in rows]
    n = len(reports)
    for checker in ("v1", "v2", "v3"):
        checks = [check_report(ctx, tx, rep, checker=checker) for tx, rep in reports]
        labels = Counter(lab for c in checks for lab in c.evidence_labels)
        print(f"\nchecker {checker}: pass {sum(c.passed for c in checks)}/{n}")
        for name in CHECKS:
            print(f"  {name:<26} {sum(getattr(c, name) for c in checks):>3}/{n}")
        print("  evidence labels:", dict(labels.most_common()))
    print("\nnumbers in summaries that no tool output supports (checker v2):")
    for tx, rep in reports:
        if rep is not None and (bad := unexplained_numbers(ctx, tx, rep)):
            print(f"  tx {tx}: {', '.join(bad)}")


if __name__ == "__main__":
    main()
