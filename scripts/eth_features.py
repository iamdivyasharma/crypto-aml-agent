"""Pull ERC-20 activity for addresses over a block range and write one feature row per address.

ETH_RPC_URL=https://... python scripts/eth_features.py --addresses addrs.txt --blocks 2000 --out eth_features.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from cryptoaml.ethereum.features import address_features
from cryptoaml.ethereum.logs import RpcClient, fetch_address_events


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--addresses", type=Path, required=True, help="text file, one 0x address per line")
    p.add_argument("--blocks", type=int, default=2_000, help="how many recent blocks to scan")
    p.add_argument("--chunk", type=int, default=500, help="blocks per eth_getLogs call (provider limit)")
    p.add_argument("--out", type=Path, default=Path("eth_features.csv"))
    args = p.parse_args()

    client = RpcClient()
    head = client.block_number()
    start = head - args.blocks + 1
    rows = []
    for addr in [a.strip() for a in args.addresses.read_text().splitlines() if a.strip()]:
        events = fetch_address_events(client, addr, start, head, chunk=args.chunk)
        rows.append({"address": addr.lower(), "from_block": start, "to_block": head, **address_features(addr, events)})
        print(f"{addr}: {len(events)} events")
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"wrote {len(rows)} rows -> {args.out}")


if __name__ == "__main__":
    main()
