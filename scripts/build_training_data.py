"""Build SFT and DPO files from scored samples.

    python scripts/build_training_data.py --samples runs/learning/samples_*.jsonl --out runs/learning
    python scripts/build_training_data.py --samples ... --dpo-only --rejected-role sft --out runs/learning
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cryptoaml.learning.data import build_dpo, build_sft, sampling_stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--samples", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rejected-role", default="student")
    p.add_argument("--dpo-only", action="store_true")
    args = p.parse_args()
    samples = [json.loads(x) for f in args.samples for x in f.read_text().splitlines() if x.strip()]
    samples = [s for s in samples if s["split"] == "train"]
    stats = sampling_stats(samples)
    print(json.dumps(stats, indent=2))
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.dpo_only:
        sft = build_sft(samples)
        (args.out / "sft.jsonl").write_text("".join(json.dumps(r) + "\n" for r in sft))
        print(f"sft examples: {len(sft)} ({sum(r['source'] == 'student' for r in sft)} from the student itself)")
    dpo = build_dpo(samples, rejected_role=args.rejected_role)
    (args.out / "dpo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in dpo))
    print(f"dpo pairs: {len(dpo)} (rejected from {args.rejected_role})")
    (args.out / f"data_stats_{args.rejected_role}.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
