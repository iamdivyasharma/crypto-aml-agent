"""Per-address behavioural features from decoded ERC-20 events.

The features target patterns seen in scams and laundering: fan-in/fan-out to many counterparties,
fast pass-through (funds leave soon after arriving), and unlimited token approvals, which wallet
drainers rely on.
"""

from __future__ import annotations

import numpy as np

from cryptoaml.ethereum.logs import MAX_UINT256, TokenEvent

FEATURE_NAMES = [
    "n_transfers_in",
    "n_transfers_out",
    "n_unique_senders",
    "n_unique_receivers",
    "n_tokens",
    "fan_out_ratio",
    "n_approvals",
    "n_unlimited_approvals",
    "n_unique_spenders",
    "active_blocks",
    "median_blocks_between_transfers",
    "pass_through_share",
    "self_transfer_share",
]


def address_features(address: str, events: list[TokenEvent], pass_through_blocks: int = 10) -> dict[str, float]:
    me = address.lower()
    inc = [e for e in events if e.event == "Transfer" and e.dst == me]
    out = [e for e in events if e.event == "Transfer" and e.src == me]
    appr = [e for e in events if e.event == "Approval" and e.src == me]
    transfers = sorted({(e.block, e.log_index): e for e in inc + out}.values(), key=lambda e: (e.block, e.log_index))

    blocks = [e.block for e in transfers]
    gaps = np.diff(blocks) if len(blocks) > 1 else np.array([])

    # Pass-through: share of outgoing transfers of a token that follow an incoming transfer of the same
    # token within `pass_through_blocks` blocks.
    last_in: dict[str, int] = {}
    passed = 0
    for e in transfers:
        if e.dst == me:
            last_in[e.token] = e.block
        if e.src == me and e.token in last_in and e.block - last_in[e.token] <= pass_through_blocks:
            passed += 1

    n_out = len(out)
    return {
        "n_transfers_in": float(len(inc)),
        "n_transfers_out": float(n_out),
        "n_unique_senders": float(len({e.src for e in inc})),
        "n_unique_receivers": float(len({e.dst for e in out})),
        "n_tokens": float(len({e.token for e in transfers})),
        "fan_out_ratio": len({e.dst for e in out}) / max(1, len({e.src for e in inc})),
        "n_approvals": float(len(appr)),
        "n_unlimited_approvals": float(sum(e.value >= MAX_UINT256 // 2 for e in appr)),
        "n_unique_spenders": float(len({e.dst for e in appr})),
        "active_blocks": float(blocks[-1] - blocks[0]) if blocks else 0.0,
        "median_blocks_between_transfers": float(np.median(gaps)) if len(gaps) else 0.0,
        "pass_through_share": passed / n_out if n_out else 0.0,
        "self_transfer_share": sum(e.src == e.dst == me for e in transfers) / max(1, len(transfers)),
    }
