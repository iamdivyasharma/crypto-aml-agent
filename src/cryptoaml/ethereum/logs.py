"""Fetch and decode ERC-20 Transfer/Approval logs through standard Ethereum JSON-RPC (eth_getLogs).

Works with any node or provider URL (your own node, Alchemy, Infura, a public RPC). Set ETH_RPC_URL.
Providers cap the block range per call, so ranges are fetched in chunks.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import httpx

TRANSFER_TOPIC = "0xddf252ad1be2c89b69c2b068fc378daa952ba7f163c4a11628f55a4df523b3ef"
APPROVAL_TOPIC = "0x8c5be1e5ebec7d5bd14f71427d1e84f3dd0314c0f7b2291e5b200ac8c7c3b925"
EVENT_NAMES = {TRANSFER_TOPIC: "Transfer", APPROVAL_TOPIC: "Approval"}
MAX_UINT256 = 2**256 - 1


@dataclass(frozen=True)
class TokenEvent:
    event: str  # "Transfer" or "Approval"
    token: str  # contract address
    src: str  # from / owner
    dst: str  # to / spender
    value: int  # raw amount (not scaled by decimals)
    block: int
    tx_hash: str
    log_index: int


def address_topic(address: str) -> str:
    """Left-pad a 20-byte address to a 32-byte topic."""
    return "0x" + address.lower().removeprefix("0x").rjust(64, "0")


def _topic_to_address(topic: str) -> str:
    return "0x" + topic[-40:].lower()


def decode_log(log: dict) -> TokenEvent | None:
    """Decode one raw log. ERC-721 Transfers (tokenId indexed, 4 topics) and other events return None."""
    topics = log.get("topics", [])
    if len(topics) != 3 or topics[0] not in EVENT_NAMES:
        return None
    data = log.get("data", "0x")
    value = int(data, 16) if data not in ("0x", "") else 0
    return TokenEvent(
        event=EVENT_NAMES[topics[0]],
        token=log["address"].lower(),
        src=_topic_to_address(topics[1]),
        dst=_topic_to_address(topics[2]),
        value=value,
        block=int(log["blockNumber"], 16),
        tx_hash=log["transactionHash"],
        log_index=int(log["logIndex"], 16),
    )


class RpcClient:
    def __init__(self, url: str | None = None, timeout: float = 30.0, transport: httpx.BaseTransport | None = None):
        self.url = url or os.environ["ETH_RPC_URL"]
        self._http = httpx.Client(timeout=timeout, transport=transport)
        self._id = 0

    def call(self, method: str, params: list) -> object:
        self._id += 1
        r = self._http.post(self.url, json={"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        r.raise_for_status()
        body = r.json()
        if "error" in body:
            raise RuntimeError(f"{method} failed: {body['error']}")
        return body["result"]

    def block_number(self) -> int:
        return int(self.call("eth_blockNumber", []), 16)

    def get_logs(self, from_block: int, to_block: int, topics: list) -> list[dict]:
        return self.call("eth_getLogs", [{"fromBlock": hex(from_block), "toBlock": hex(to_block), "topics": topics}])


def fetch_address_events(
    client: RpcClient, address: str, from_block: int, to_block: int, chunk: int = 2_000
) -> list[TokenEvent]:
    """All ERC-20 Transfers in/out of `address` and Approvals it granted, de-duplicated and ordered."""
    a = address_topic(address)
    queries = [
        [TRANSFER_TOPIC, a],  # sent
        [TRANSFER_TOPIC, None, a],  # received
        [APPROVAL_TOPIC, a],  # approvals granted by the address
    ]
    seen: dict[tuple[str, int], TokenEvent] = {}
    for start in range(from_block, to_block + 1, chunk):
        end = min(start + chunk - 1, to_block)
        for topics in queries:
            for raw in client.get_logs(start, end, topics):
                ev = decode_log(raw)
                if ev is not None:
                    seen[(ev.tx_hash, ev.log_index)] = ev
    return sorted(seen.values(), key=lambda e: (e.block, e.log_index))
