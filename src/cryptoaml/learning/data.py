"""Turn scored samples into training data.

SFT (rejection sampling): passing reports only. The student's own passes come first (on-policy:
text the model can already produce), then the teacher's (distillation for transactions the student
never got right).
DPO: (chosen = a passing report, rejected = a failing student report) for the same transaction.
Rejected reports are the near-misses (highest reward among failures): they differ from a pass in
one or two details, such as a misread count, which is exactly what the model has to learn.
"""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any


def _by_tx(samples: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        out[int(s["tx_id"])].append(s)
    return out


def _unique(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen, out = set(), []
    for r in rows:
        key = r["text"].strip()
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def build_sft(samples: list[dict[str, Any]], per_tx: int = 2) -> list[dict[str, Any]]:
    rows = []
    for tx_id, group in _by_tx(samples).items():
        passes = [s for s in group if s["passed"]]
        passes.sort(key=lambda s: s["role"] != "student")  # student first, stable otherwise
        rows += [{"tx_id": tx_id, "completion": s["text"].strip(), "source": s["role"]}
                 for s in _unique(passes)[:per_tx]]
    return rows


def build_dpo(samples: list[dict[str, Any]], per_tx: int = 2, seed: int = 0,
              rejected_role: str = "student") -> list[dict[str, Any]]:
    """rejected_role: whose failures are used. After SFT, sample the SFT model and pass "sft", so the
    pairs are on-policy for the model DPO is about to train."""
    rng = random.Random(seed)
    pairs = []
    for tx_id, group in _by_tx(samples).items():
        chosen = _unique([s for s in group if s["passed"]])
        rejected = _unique([s for s in group if not s["passed"] and s["role"] == rejected_role])
        if not chosen or not rejected:
            continue
        chosen.sort(key=lambda s: s["role"] != rejected_role)
        rejected.sort(key=lambda s: -s["reward"])
        for i, r in enumerate(rejected[:per_tx]):
            c = chosen[i % len(chosen)]
            pairs.append({"tx_id": tx_id, "chosen": c["text"].strip(), "rejected": r["text"].strip(),
                          "chosen_source": c["role"], "rejected_reward": r["reward"]})
    rng.shuffle(pairs)
    return pairs


def sampling_stats(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Per role: share of samples that pass, and share of transactions with at least one pass."""
    out = {}
    for role in sorted({s["role"] for s in samples}):
        mine = [s for s in samples if s["role"] == role]
        by = _by_tx(mine)
        out[role] = {
            "samples": len(mine),
            "transactions": len(by),
            "sample_pass_rate": round(sum(s["passed"] for s in mine) / max(1, len(mine)), 4),
            "tx_with_a_pass": round(sum(any(s["passed"] for s in g) for g in by.values()) / max(1, len(by)), 4),
        }
    return out
