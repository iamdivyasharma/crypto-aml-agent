"""Re-score saved reports with the current checker, under both evidence rules.

    uv run python scripts/recheck_reports.py reports/qwen2.5-3b/sample_reports.jsonl

strict-v1: evidence `field` must be a top-level key or a top-reason feature name (the rule the
first run was scored with). paths: `field` may also be a path such as neighbours[0].risk_score.
Comparing the two separates "the model cited a real number but could not address it" from
"the model cited a wrong number".
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from cryptoaml.agent.evaluate_agent import check_report
from cryptoaml.agent.runner import load_context
from cryptoaml.agent.schema import InvestigationReport


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("reports", type=Path)
    p.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = p.parse_args()

    ctx = load_context(args.artifacts)
    rows = [json.loads(line) for line in args.reports.read_text().splitlines() if line.strip()]
    for mode, allow_paths in (("strict-v1", False), ("paths", True)):
        checks = []
        for r in rows:
            report = InvestigationReport.model_validate(r["report"]) if r["report"] else None
            checks.append(check_report(ctx, r["tx_id"], report, allow_paths=allow_paths))
        n = len(checks)
        labels = Counter(lab for c in checks for lab in c.evidence_labels)
        print(
            f"\n{mode}: pass {sum(c.passed for c in checks)}/{n}, "
            f"evidence grounded {sum(c.evidence_grounded for c in checks)}/{n}"
        )
        print("  evidence labels:", dict(labels.most_common()))


if __name__ == "__main__":
    main()
