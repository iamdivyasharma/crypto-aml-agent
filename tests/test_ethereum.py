import json

import httpx

from cryptoaml.ethereum.features import FEATURE_NAMES, address_features
from cryptoaml.ethereum.logs import (
    APPROVAL_TOPIC,
    MAX_UINT256,
    TRANSFER_TOPIC,
    RpcClient,
    address_topic,
    decode_log,
    fetch_address_events,
)

ME = "0x" + "a" * 40
ALICE = "0x" + "b" * 40
BOB = "0x" + "c" * 40
DRAINER = "0x" + "d" * 40
TOKEN = "0x" + "e" * 40


def raw(topic, src, dst, value, block, idx):
    return {
        "address": TOKEN,
        "topics": [topic, address_topic(src), address_topic(dst)],
        "data": hex(value),
        "blockNumber": hex(block),
        "transactionHash": f"0x{block:064x}",
        "logIndex": hex(idx),
    }


LOGS = [
    raw(TRANSFER_TOPIC, ALICE, ME, 100, 10, 0),  # in
    raw(TRANSFER_TOPIC, ME, BOB, 90, 12, 0),  # out 2 blocks later -> pass-through
    raw(APPROVAL_TOPIC, ME, DRAINER, MAX_UINT256, 50, 0),  # unlimited approval
    raw(TRANSFER_TOPIC, ME, ALICE, 5, 100, 0),  # out, long after
]


def test_decode_skips_erc721_and_unknown():
    assert decode_log(LOGS[0]).event == "Transfer"
    nft = dict(LOGS[0], topics=[*LOGS[0]["topics"], "0x" + "0" * 64])
    assert decode_log(nft) is None
    assert decode_log(dict(LOGS[0], topics=["0x1234", *LOGS[0]["topics"][1:]])) is None


def test_features_detect_pass_through_and_unlimited_approval():
    events = [decode_log(lg) for lg in LOGS]
    f = address_features(ME, events)
    assert set(f) == set(FEATURE_NAMES)
    assert f["n_transfers_in"] == 1 and f["n_transfers_out"] == 2
    assert f["pass_through_share"] == 0.5
    assert f["n_unlimited_approvals"] == 1
    assert f["fan_out_ratio"] == 2.0


def test_fetch_dedupes_across_queries_and_chunks():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body["params"][0])
        # every query returns all logs: the client must de-duplicate by (tx, logIndex)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": LOGS})

    client = RpcClient(url="http://fake", transport=httpx.MockTransport(handler))
    events = fetch_address_events(client, ME, 0, 199, chunk=100)
    assert len(calls) == 2 * 3  # 2 chunks x 3 topic queries
    assert len(events) == 4
    assert [e.block for e in events] == sorted(e.block for e in events)
