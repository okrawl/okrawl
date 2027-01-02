"""X Layer bridge: syncs crawler registrations, builds the daily reward tree, signs contributions with ML-DSA-65.

Flow (every day, around 00:05 UTC):
    python -m crawler chain sync                     # add newly started crawlers to the server
    python -m crawler chain keys                     # create ML-DSA keys for new crawlers and write their hashes on chain
    python -m crawler chain rewards --day 2026-12-28 --pool 1.25   # yesterday's reward tree (OKB)
    python -m crawler chain post --day 2026-12-28    # post the tree to RewardDistributor

Environment variables:
    XLAYER_RPC            RPC URL (e.g. https://rpc.xlayer.tech or testnet)
    OKRAWL_REGISTRY       CrawlerRegistry address
    OKRAWL_DISTRIBUTOR    RewardDistributor address
    OKRAWL_OPERATOR_KEY   server key that writes key hashes and posts epochs (holds a little OKB for gas only)
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from eth_abi import encode as abi_encode
from eth_utils import keccak, to_checksum_address

from .store import Store

# --------------------------------------------------------------------------- Merkle (OpenZeppelin compatible)
#
# Identical to OpenZeppelin's StandardMerkleTree: leaf = keccak(keccak(abi.encode(...))),
# leaves are sorted by hash, the tree is stored as an array, and pairs are sorted before hashing.
# Proofs therefore verify with both MerkleProof.verify and OZ's JS library.


def leaf_hash(account: str, epoch: int, amount: int) -> bytes:
    return keccak(keccak(abi_encode(["address", "uint64", "uint256"], [to_checksum_address(account), epoch, amount])))


def _hash_pair(a: bytes, b: bytes) -> bytes:
    return keccak(a + b if a < b else b + a)


@dataclass
class MerkleTree:
    tree: list[bytes]
    leaf_index: dict[bytes, int]  # leaf hash -> position in the tree

    @classmethod
    def build(cls, leaves: list[bytes]) -> "MerkleTree":
        if not leaves:
            raise ValueError("empty tree")
        leaves = sorted(leaves)
        n = len(leaves)
        tree: list[bytes] = [b""] * (2 * n - 1)
        for i, lf in enumerate(leaves):
            tree[len(tree) - 1 - i] = lf
        for i in range(len(tree) - 1 - n, -1, -1):
            tree[i] = _hash_pair(tree[2 * i + 1], tree[2 * i + 2])
        return cls(tree, {tree[len(tree) - 1 - i]: len(tree) - 1 - i for i in range(n)})

    @property
    def root(self) -> bytes:
        return self.tree[0]

    def proof(self, leaf: bytes) -> list[bytes]:
        i = self.leaf_index[leaf]
        out = []
        while i > 0:
            out.append(self.tree[i - 1 if i % 2 == 0 else i + 1])
            i = (i - 1) // 2
        return out


def verify_proof(proof: list[bytes], root: bytes, leaf: bytes) -> bool:
    h = leaf
    for p in proof:
        h = _hash_pair(h, p)
    return h == root


# --------------------------------------------------------------------------- days

def utc_day_number(day: str) -> int:
    d = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(d.timestamp()) // 86400


def day_bounds(epoch: int) -> tuple[float, float]:
    return epoch * 86400.0, (epoch + 1) * 86400.0


def day_leaves(store: Store, epoch: int) -> list[str]:
    """The sha256 hashes of the documents added that day, in the order they were stored: the leaves of its root."""
    a, b = day_bounds(epoch)
    rows = store.query("SELECT sha256 FROM documents WHERE fetched_at >= ? AND fetched_at < ? ORDER BY id", (a, b))
    return [r["sha256"] for r in rows]


def dataset_root_for_day(store: Store, epoch: int, leaves: list[str] | None = None) -> str:
    """Binary Merkle root over the sha256 hashes of documents added that day (same method as export.py)."""
    from .export import merkle_root
    return "0x" + merkle_root(day_leaves(store, epoch) if leaves is None else leaves)


def write_day_leaves(out_dir: Path, epoch: int, leaves: list[str], dataset_root: str) -> Path:
    """Keeps the day's leaves next to its reward file (rewards/leaves/<epoch>.json), so okrawl.fun/verify can prove a
    page is in the day's root even if a later quality pass takes documents of that day out of the dataset."""
    from .export import merkle_root
    if "0x" + merkle_root(leaves) != dataset_root:
        raise ValueError(f"leaves of day {epoch} do not give its dataset root {dataset_root}")
    path = out_dir / "leaves" / f"{epoch}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"epoch": epoch, "dataset_root": dataset_root, "leaves": leaves}))
    return path


# --------------------------------------------------------------------------- post-quantum keys

def _mldsa():
    from dilithium_py.ml_dsa import ML_DSA_65
    return ML_DSA_65


def ensure_crawler_key(store: Store, crawler_id: str) -> dict:
    """Creates an ML-DSA-65 key pair for the crawler if it has none. The secret key stays on the server, where crawlers
    run; the signature binds "this data was credited to this crawler by the OKrawl pipeline" in a post-quantum way."""
    r = store.query("SELECT pk, key_hash, registered FROM crawler_keys WHERE crawler_id=?", (crawler_id,))
    if r:
        return {"pk": bytes(r[0]["pk"]), "key_hash": r[0]["key_hash"], "registered": bool(r[0]["registered"])}
    pk, sk = _mldsa().keygen()
    kh = "0x" + keccak(pk).hex()
    store.execute("INSERT INTO crawler_keys(crawler_id, pk, sk, key_hash, created_at) VALUES (?,?,?,?,?)",
                  (crawler_id, pk, sk, kh, time.time()))
    return {"pk": pk, "key_hash": kh, "registered": False}


CONTRIBUTION_DOMAIN = "OKRAWL_CONTRIBUTION_V2"


def contribution_message(network_chain_id: int, registry: str, epoch: int, crawler_chain_id: int, tokens: int,
                         docs: int, dataset_root: str) -> bytes:
    """Signed message: domain tag + network + registry + day + crawler + contribution + that day's dataset root.
    Identical to ContributionVerifier.contributionMessage. The 32-byte keccak hash is what X Layer's ML-DSA-65
    precompile verifies (cheap and fixed length); network and registry stop replays on another chain or deployment."""
    payload = abi_encode(
        ["string", "uint256", "address", "uint64", "uint256", "uint256", "uint256", "bytes32"],
        [CONTRIBUTION_DOMAIN, network_chain_id, to_checksum_address(registry), epoch, crawler_chain_id, tokens, docs,
         bytes.fromhex(dataset_root[2:])],
    )
    return keccak(payload)


def sign_contribution(store: Store, crawler_id: str, msg: bytes) -> bytes:
    sk = bytes(store.query("SELECT sk FROM crawler_keys WHERE crawler_id=?", (crawler_id,))[0]["sk"])
    return _mldsa().sign(sk, msg)


def verify_contribution(pk: bytes, msg: bytes, sig: bytes) -> bool:
    return _mldsa().verify(pk, msg, sig)


# --------------------------------------------------------------------------- daily rewards

def compute_rewards(store: Store, epoch: int, pool_wei: int, out_dir: Path | None = None, *,
                    network_chain_id: int, registry: str) -> dict:
    """Splits `pool_wei` OKB by the unique data that crawlers registered on chain added that day.

    - Only crawlers with an owner (started on chain) earn; team crawlers' data stays in the dataset.
    - An owner with several crawlers gets one leaf with their shares added up.
    - Rounding dust goes to the largest share; the total is always exactly pool_wei.
    """
    a, b = day_bounds(epoch)
    leaves = day_leaves(store, epoch)
    rows = store.query(
        "SELECT c.id, c.chain_id, c.owner, COALESCE(SUM(d.est_tokens),0) AS tokens, COUNT(d.id) AS docs "
        "FROM crawlers c JOIN documents d ON d.crawler_id=c.id AND d.fetched_at >= ? AND d.fetched_at < ? "
        "WHERE c.chain_id IS NOT NULL AND c.owner IS NOT NULL GROUP BY c.id ORDER BY c.chain_id", (a, b))
    dataset_root = dataset_root_for_day(store, epoch, leaves)
    if out_dir is not None:
        write_day_leaves(out_dir, epoch, leaves, dataset_root)
    total_tokens = sum(r["tokens"] for r in rows)
    result: dict = {"epoch": epoch, "day": datetime.fromtimestamp(a, timezone.utc).strftime("%Y-%m-%d"),
                    "network_chain_id": network_chain_id, "registry": to_checksum_address(registry),
                    "dataset_root": dataset_root, "pool": str(pool_wei), "crawlers": [], "claims": {}}
    if total_tokens == 0 or pool_wei <= 0:
        result.update(total="0", rewards_root=None)
        return result

    per_owner: dict[str, int] = {}
    for r in rows:
        share = pool_wei * r["tokens"] // total_tokens
        owner = to_checksum_address(r["owner"])
        per_owner[owner] = per_owner.get(owner, 0) + share
        key = ensure_crawler_key(store, r["id"])
        msg = contribution_message(network_chain_id, registry, epoch, r["chain_id"], r["tokens"], r["docs"],
                                   dataset_root)
        sig = sign_contribution(store, r["id"], msg)
        result["crawlers"].append({
            "crawler_id": r["chain_id"], "owner": owner, "tokens": r["tokens"], "docs": r["docs"], "reward": str(share),
            "pq": {"scheme": "ML-DSA-65", "key_hash": key["key_hash"], "message": "0x" + msg.hex(),
                   "signature_sha256": hashlib.sha256(sig).hexdigest(), "signature": "0x" + sig.hex(),
                   "public_key": "0x" + key["pk"].hex()},
        })
    dust = pool_wei - sum(per_owner.values())
    if dust:
        top = max(per_owner, key=lambda k: per_owner[k])
        per_owner[top] += dust
    per_owner = {k: v for k, v in per_owner.items() if v > 0}

    leaves = {acct: leaf_hash(acct, epoch, amt) for acct, amt in per_owner.items()}
    tree = MerkleTree.build(list(leaves.values()))
    result["rewards_root"] = "0x" + tree.root.hex()
    result["total"] = str(sum(per_owner.values()))
    result["claims"] = {acct: {"amount": str(amt), "proof": ["0x" + p.hex() for p in tree.proof(leaves[acct])]}
                        for acct, amt in sorted(per_owner.items())}
    assert int(result["total"]) == pool_wei
    for acct, c in result["claims"].items():  # self-check
        assert verify_proof([bytes.fromhex(p[2:]) for p in c["proof"]], tree.root, leaves[acct])
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{epoch}.json").write_text(json.dumps(result, indent=2))
    return result


# --------------------------------------------------------------------------- chain transactions

REGISTRY_ABI = [
    {"type": "event", "name": "CrawlerSpawned", "anonymous": False, "inputs": [
        {"name": "id", "type": "uint256", "indexed": True}, {"name": "owner", "type": "address", "indexed": True},
        {"name": "name", "type": "string", "indexed": False}, {"name": "burned", "type": "uint256", "indexed": False},
        {"name": "staked", "type": "uint256", "indexed": False}]},
    {"type": "event", "name": "CrawlerStopped", "anonymous": False, "inputs": [
        {"name": "id", "type": "uint256", "indexed": True}, {"name": "owner", "type": "address", "indexed": True},
        {"name": "unlockAt", "type": "uint64", "indexed": False}]},
    {"type": "function", "name": "setCrawlerKey", "stateMutability": "nonpayable",
     "inputs": [{"name": "id", "type": "uint256"}, {"name": "pqKeyHash", "type": "bytes32"}], "outputs": []},
    {"type": "function", "name": "crawler", "stateMutability": "view", "inputs": [{"name": "id", "type": "uint256"}],
     "outputs": [{"name": "", "type": "tuple", "components": [
         {"name": "owner", "type": "address"}, {"name": "spawnedAt", "type": "uint64"},
         {"name": "unlockAt", "type": "uint64"}, {"name": "stake", "type": "uint128"},
         {"name": "pqKeyHash", "type": "bytes32"}, {"name": "name", "type": "string"}]}]},
]
DISTRIBUTOR_ABI = [
    {"type": "function", "name": "postEpoch", "stateMutability": "nonpayable", "inputs": [
        {"name": "epoch", "type": "uint64"}, {"name": "rewardsRoot", "type": "bytes32"},
        {"name": "datasetRoot", "type": "bytes32"}, {"name": "total", "type": "uint256"}], "outputs": []},
    {"type": "function", "name": "available", "stateMutability": "view", "inputs": [],
     "outputs": [{"name": "", "type": "uint256"}]},
    {"type": "function", "name": "maxPerEpoch", "stateMutability": "view", "inputs": [],
     "outputs": [{"name": "", "type": "uint256"}]},
    {"type": "function", "name": "epochs", "stateMutability": "view", "inputs": [{"name": "", "type": "uint64"}],
     "outputs": [{"name": "rewardsRoot", "type": "bytes32"}, {"name": "datasetRoot", "type": "bytes32"},
                 {"name": "total", "type": "uint128"}, {"name": "claimed", "type": "uint128"},
                 {"name": "postedAt", "type": "uint64"}, {"name": "closed", "type": "bool"}]},
]


def _w3(rpc: str):
    from web3 import Web3
    w3 = Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 30}))
    if not w3.is_connected():
        raise RuntimeError(f"cannot connect to RPC: {rpc}")
    return w3


def sync_spawns(store: Store, rpc: str, registry: str, start_block: int = 0, chunk: int = 100) -> list[dict]:
    """Records crawlers started and stopped since the last sync. Safe to run again.

    `start_block` is used only on the first sync (later syncs continue where the last one stopped); set it to the
    registry's deployment block. X Layer's public RPC returns logs for at most 100 blocks per request (1 block/s)."""
    w3 = _w3(rpc)
    c = w3.eth.contract(address=to_checksum_address(registry), abi=REGISTRY_ABI)
    key = f"sync:{registry.lower()}"
    frm = int(store.meta_get(key, str(start_block)))
    head = w3.eth.block_number
    added = []
    while frm <= head:
        to = min(frm + chunk - 1, head)
        evs = list(c.events.CrawlerSpawned().get_logs(from_block=frm, to_block=to)) + \
            list(c.events.CrawlerStopped().get_logs(from_block=frm, to_block=to))
        for ev in sorted(evs, key=lambda e: (e["blockNumber"], e["logIndex"])):
            blk = w3.eth.get_block(ev["blockNumber"])
            if ev["event"] == "CrawlerSpawned":
                cid = store.upsert_registered(ev["args"]["id"], ev["args"]["name"], ev["args"]["owner"], blk["timestamp"])
                added.append({"event": "spawned", "id": ev["args"]["id"], "crawler": cid,
                              "name": ev["args"]["name"], "owner": ev["args"]["owner"]})
            else:
                store.mark_stopped(ev["args"]["id"], blk["timestamp"])
                added.append({"event": "stopped", "id": ev["args"]["id"]})
        store.meta_set(key, str(to + 1))
        frm = to + 1
    return added


DEPOSITED_TOPIC = "0x" + keccak(text="Deposited(address,uint256)").hex()
EPOCH_POSTED_TOPIC = "0x" + keccak(text="EpochPosted(uint64,bytes32,bytes32,uint256)").hex()
CLAIMED_TOPIC = "0x" + keccak(text="Claimed(uint64,address,uint256)").hex()


def pool_key(distributor: str) -> str:
    return f"pool:{distributor.lower()}"


def sync_pool_events(store: Store, rpc: str, distributor: str, start_block: int = 0, chunk: int = 100) -> dict:
    """Remembers the latest Deposited and EpochPosted events of RewardDistributor, for the site's reward timing.

    Only the transaction hash, block and decoded values are stored; the site reads each transaction back from the
    chain itself before showing it. Continues from where the last run stopped (100-block log limit, as above)."""
    from eth_abi import decode as abi_decode
    w3 = _w3(rpc)
    addr = to_checksum_address(distributor)
    cursor = f"pool-sync:{distributor.lower()}"
    frm = int(store.meta_get(cursor, str(start_block)))
    head = w3.eth.block_number
    state = json.loads(store.meta_get(pool_key(distributor), "{}"))
    while frm <= head:
        to = min(frm + chunk - 1, head)
        logs = w3.eth.get_logs({"address": addr, "fromBlock": frm, "toBlock": to,
                                "topics": [[DEPOSITED_TOPIC, EPOCH_POSTED_TOPIC]]})
        for lg in sorted(logs, key=lambda x: (x["blockNumber"], x["logIndex"])):
            topic = "0x" + bytes(lg["topics"][0]).hex()
            data = bytes(lg["data"])
            ts = w3.eth.get_block(lg["blockNumber"])["timestamp"]
            rec = {"tx": "0x" + bytes(lg["transactionHash"]).hex(), "block": lg["blockNumber"], "time": ts}
            if topic == DEPOSITED_TOPIC:
                (amount,) = abi_decode(["uint256"], data)
                rec |= {"from": to_checksum_address(bytes(lg["topics"][1])[-20:]), "amount": str(amount)}
                state["deposit"] = rec
            else:
                epoch = int.from_bytes(bytes(lg["topics"][1]), "big")
                _, _, total = abi_decode(["bytes32", "bytes32", "uint256"], data)
                rec |= {"epoch": epoch, "day": datetime.fromtimestamp(epoch * 86400, timezone.utc).strftime("%Y-%m-%d"),
                        "total": str(total)}
                state["epoch"] = rec
        store.meta_set(pool_key(distributor), json.dumps(state))
        store.meta_set(cursor, str(to + 1))
        frm = to + 1
    # what the next nightly run would pay out if nothing changes: the pool, capped by the daily limit (auto_pool)
    c = w3.eth.contract(address=addr, abi=DISTRIBUTOR_ABI)
    state["balance"] = {"available": str(c.functions.available().call()), "cap": str(c.functions.maxPerEpoch().call()),
                        "block": head, "time": int(time.time())}
    store.meta_set(pool_key(distributor), json.dumps(state))
    return state


def claims_key(distributor: str) -> str:
    return f"claims:{distributor.lower()}"


def sync_claims(store: Store, rpc: str, distributor: str, start_block: int = 0, chunk: int = 100) -> dict:
    """Remembers every Claimed event of RewardDistributor: which owner took which day's share, in which transaction,
    so a crawler's page can show each paid day as claimed (with the transaction) or not claimed yet.

    Stored as {"<epoch>:<owner, lower case>": {tx, block, time, amount}}. Has its own cursor, so on the first run it
    reads back from `start_block` even where the pool sync is already ahead."""
    from eth_abi import decode as abi_decode
    w3 = _w3(rpc)
    addr = to_checksum_address(distributor)
    cursor = f"claim-sync:{distributor.lower()}"
    frm = int(store.meta_get(cursor, str(start_block)))
    head = w3.eth.block_number
    claims = json.loads(store.meta_get(claims_key(distributor), "{}"))
    while frm <= head:
        to = min(frm + chunk - 1, head)
        logs = w3.eth.get_logs({"address": addr, "fromBlock": frm, "toBlock": to, "topics": [CLAIMED_TOPIC]})
        for lg in sorted(logs, key=lambda x: (x["blockNumber"], x["logIndex"])):
            epoch = int.from_bytes(bytes(lg["topics"][1]), "big")
            account = to_checksum_address(bytes(lg["topics"][2])[-20:])
            (amount,) = abi_decode(["uint256"], bytes(lg["data"]))
            claims[f"{epoch}:{account.lower()}"] = {
                "tx": "0x" + bytes(lg["transactionHash"]).hex(), "block": lg["blockNumber"],
                "time": w3.eth.get_block(lg["blockNumber"])["timestamp"], "amount": str(amount)}
        store.meta_set(claims_key(distributor), json.dumps(claims))
        store.meta_set(cursor, str(to + 1))
        frm = to + 1
    return claims


# Every event of OKrawl's contracts that the public activity list shows: topic -> (kind, decoder)
def _activity_decoders() -> dict:
    from eth_abi import decode as d
    addr = lambda t: to_checksum_address(bytes(t)[-20:])
    num = lambda t: int.from_bytes(bytes(t), "big")
    return {
        "0x" + keccak(text="CrawlerSpawned(uint256,address,string,uint256,uint256)").hex(): ("spawned", lambda t, b: dict(
            zip(("name", "burned", "staked"), d(["string", "uint256", "uint256"], b)), id=num(t[1]), owner=addr(t[2]))),
        "0x" + keccak(text="CrawlerStopped(uint256,address,uint64)").hex(): ("stopped", lambda t, b: {
            "id": num(t[1]), "owner": addr(t[2])}),
        DEPOSITED_TOPIC: ("deposited", lambda t, b: {"from": addr(t[1]), "amount": d(["uint256"], b)[0]}),
        EPOCH_POSTED_TOPIC: ("posted", lambda t, b: {"epoch": num(t[1]), "total": d(["bytes32", "bytes32", "uint256"], b)[2]}),
        CLAIMED_TOPIC: ("claimed", lambda t, b: {"epoch": num(t[1]), "account": addr(t[2]), "amount": d(["uint256"], b)[0]}),
        "0x" + keccak(text="EpochClosed(uint64,uint256,address)").hex(): ("closed", lambda t, b: dict(
            zip(("returned", "to"), d(["uint256", "address"], b)), epoch=num(t[1]))),
        "0x" + keccak(text="Withdrawn(address,uint256)").hex(): ("withdrawn", lambda t, b: {
            "to": addr(t[1]), "amount": d(["uint256"], b)[0]}),
        "0x" + keccak(text="ContributionVerified(uint64,uint256,uint256,uint256,bytes32,bytes32)").hex(): (
            "verified", lambda t, b: dict(zip(("tokens", "docs"), d(["uint256", "uint256", "bytes32", "bytes32"], b)[:2]),
                                          epoch=num(t[1]), id=num(t[2]))),
    }


def sync_activity(store: Store, rpc: str, contracts: list[str], start_block: int = 0, chunk: int = 100) -> int:
    """Records every event of OKrawl's contracts (crawlers started and stopped, pool deposits, posted reward days,
    claims, closed days, withdrawals, verified signatures) in `chain_activity`, for the site's public activity list.
    Only what is on chain anyway: transaction, block, time and the decoded values. Safe to run again; has its own
    cursor, so the first run reads back from `start_block`. Returns the number of new events."""
    w3 = _w3(rpc)
    addrs = [to_checksum_address(a) for a in contracts if a]
    dec = _activity_decoders()
    cursor = "activity-sync:" + ",".join(sorted(a.lower() for a in addrs))
    frm = int(store.meta_get(cursor, str(start_block)))
    head = w3.eth.block_number
    times: dict[int, int] = {}
    new = 0
    while frm <= head:
        to = min(frm + chunk - 1, head)
        for attempt in range(4):  # the public RPC sometimes drops a connection during a long first scan
            try:
                logs = w3.eth.get_logs({"address": addrs, "fromBlock": frm, "toBlock": to, "topics": [list(dec)]})
                break
            except Exception:  # noqa: BLE001
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        for lg in logs:
            topic = "0x" + bytes(lg["topics"][0]).hex()
            kind, fn = dec[topic]
            vals = {k: (str(v) if isinstance(v, int) and not isinstance(v, bool) and k not in ("id", "epoch") else v)
                    for k, v in fn(lg["topics"], bytes(lg["data"])).items()}
            blk = lg["blockNumber"]
            if blk not in times:
                times[blk] = w3.eth.get_block(blk)["timestamp"]
            cur = store.execute(
                "INSERT OR IGNORE INTO chain_activity (tx, log_index, block, time, contract, kind, data) "
                "VALUES (?,?,?,?,?,?,?)", ("0x" + bytes(lg["transactionHash"]).hex(), lg["logIndex"], blk, times[blk],
                                          lg["address"].lower(), kind, json.dumps(vals)))
            new += cur.rowcount
        store.meta_set(cursor, str(to + 1))
        frm = to + 1
    return new


def _send(w3, fn, key: str) -> str:
    acct = w3.eth.account.from_key(key)
    tx = fn.build_transaction({"from": acct.address, "nonce": w3.eth.get_transaction_count(acct.address),
                               "chainId": w3.eth.chain_id})
    signed = acct.sign_transaction(tx)
    h = w3.eth.send_raw_transaction(signed.raw_transaction)
    rcpt = w3.eth.wait_for_transaction_receipt(h, timeout=180)
    if rcpt["status"] != 1:
        raise RuntimeError(f"transaction failed: {h.hex()}")
    return h.hex()


def register_keys(store: Store, rpc: str, registry: str, operator_key: str) -> list[dict]:
    """Creates ML-DSA keys for registered crawlers that lack one or whose hash is not on chain, and writes the hash."""
    w3 = _w3(rpc)
    c = w3.eth.contract(address=to_checksum_address(registry), abi=REGISTRY_ABI)
    done = []
    for r in store.registered_crawlers():
        k = ensure_crawler_key(store, r["id"])
        if k["registered"]:
            continue
        onchain = c.functions.crawler(r["chain_id"]).call()[4]  # pqKeyHash
        if onchain == bytes(32):
            tx = _send(w3, c.functions.setCrawlerKey(r["chain_id"], bytes.fromhex(k["key_hash"][2:])), operator_key)
        elif "0x" + onchain.hex() == k["key_hash"]:
            tx = None
        else:
            raise RuntimeError(f"on-chain key hash differs for crawler {r['chain_id']}; inspect manually")
        store.execute("UPDATE crawler_keys SET registered=1 WHERE crawler_id=?", (r["id"],))
        done.append({"id": r["chain_id"], "key_hash": k["key_hash"], "tx": tx})
    return done


def post_epoch(rpc: str, distributor: str, operator_key: str, data: dict) -> str:
    if not data.get("rewards_root"):
        raise ValueError("no rewards to distribute for this day")
    w3 = _w3(rpc)
    c = w3.eth.contract(address=to_checksum_address(distributor), abi=DISTRIBUTOR_ABI)
    if c.functions.epochs(data["epoch"]).call()[4] != 0:
        raise RuntimeError(f"epoch {data['day']} is already posted")
    return _send(w3, c.functions.postEpoch(data["epoch"], bytes.fromhex(data["rewards_root"][2:]),
                                           bytes.fromhex(data["dataset_root"][2:]), int(data["total"])), operator_key)


def mark_posted(path: Path, data: dict, tx: str) -> None:
    """Records in the day's reward file that it is on chain, so the site counts it as earned."""
    data["posted_tx"] = tx
    path.write_text(json.dumps(data, indent=2))


VERIFIER_ABI = [
    {"type": "function", "name": "attest", "stateMutability": "nonpayable", "inputs": [
        {"name": "epoch", "type": "uint64"}, {"name": "crawlerId", "type": "uint256"},
        {"name": "tokens", "type": "uint256"}, {"name": "docs", "type": "uint256"},
        {"name": "publicKey", "type": "bytes"}, {"name": "signature", "type": "bytes"}], "outputs": []},
    {"type": "function", "name": "verified", "stateMutability": "view",
     "inputs": [{"name": "", "type": "uint64"}, {"name": "", "type": "uint256"}],
     "outputs": [{"name": "", "type": "bytes32"}]},
    {"type": "function", "name": "contributionMessage", "stateMutability": "view", "inputs": [
        {"name": "epoch", "type": "uint64"}, {"name": "crawlerId", "type": "uint256"},
        {"name": "tokens", "type": "uint256"}, {"name": "docs", "type": "uint256"},
        {"name": "datasetRoot", "type": "bytes32"}], "outputs": [{"name": "", "type": "bytes32"}]},
]


def network_chain_id(rpc: str) -> int:
    return _w3(rpc).eth.chain_id


def attest_contributions(rpc: str, verifier: str, operator_key: str, data: dict) -> list[dict]:
    """Sends each crawler's signed contribution for a posted day to ContributionVerifier, where X Layer's ML-DSA-65
    precompile checks it. Run after post_epoch (the verifier reads the day's dataset root from RewardDistributor).
    Safe to run again: contributions already verified are skipped."""
    w3 = _w3(rpc)
    c = w3.eth.contract(address=to_checksum_address(verifier), abi=VERIFIER_ABI)
    done = []
    for cr in data.get("crawlers", []):
        pq, epoch, cid = cr["pq"], data["epoch"], cr["crawler_id"]
        if c.functions.verified(epoch, cid).call() != bytes(32):
            done.append({"crawler_id": cid, "tx": None})
            continue
        # the contract must rebuild exactly the message that was signed
        onchain_msg = c.functions.contributionMessage(epoch, cid, cr["tokens"], cr["docs"],
                                                      bytes.fromhex(data["dataset_root"][2:])).call()
        if "0x" + onchain_msg.hex() != pq["message"]:
            raise RuntimeError(f"message mismatch for crawler {cid}: wrong network, registry or dataset root")
        tx = _send(w3, c.functions.attest(epoch, cid, cr["tokens"], cr["docs"], bytes.fromhex(pq["public_key"][2:]),
                                          bytes.fromhex(pq["signature"][2:])), operator_key)
        done.append({"crawler_id": cid, "tx": tx})
    return done


def auto_pool(rpc: str, distributor: str) -> int:
    """Distributable OKB waiting in the pool, capped by the daily limit. What the treasury deposits is what gets paid."""
    w3 = _w3(rpc)
    c = w3.eth.contract(address=to_checksum_address(distributor), abi=DISTRIBUTOR_ABI)
    return min(c.functions.available().call(), c.functions.maxPerEpoch().call())
