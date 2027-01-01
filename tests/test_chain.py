"""End to end on a local Hardhat chain: start crawler → sync → ML-DSA key → crawl → daily reward → claim.

To run, first:  cd contracts && npx hardhat node  and  npx hardhat run scripts/deploy.js --network localhost
Skipped when no chain is running.
"""
import asyncio
import json
import os
import shutil
from pathlib import Path

import pytest

from crawler import chain
from crawler.config import Settings
from crawler.store import Store
from crawler.worker import run_crawlers
from tests.test_e2e import site  # noqa: F401  (local test site fixture)

RPC = "http://127.0.0.1:8545"
DEPLOY = Path(__file__).resolve().parent.parent / "contracts" / "deployments" / "localhost.json"
# Hardhat's publicly known local test accounts (NEVER use on a real network)
KEYS = [
    "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80",  # 0: deployer / owner / operator
    "0x59c6995e998f97a5a0044966f0945389dc9e86dae88c7a8412f4603b6b78690d",  # 1: alice
    "0x5de4111afa1a4b94908f83103eb1f1706367c2e68ca870fc3fb9a804cdab365a",  # 2: bob
]
ERC20_ABI = [
    {"type": "function", "name": "transfer", "stateMutability": "nonpayable",
     "inputs": [{"name": "to", "type": "address"}, {"name": "v", "type": "uint256"}], "outputs": [{"type": "bool"}]},
    {"type": "function", "name": "approve", "stateMutability": "nonpayable",
     "inputs": [{"name": "s", "type": "address"}, {"name": "v", "type": "uint256"}], "outputs": [{"type": "bool"}]},
    {"type": "function", "name": "balanceOf", "stateMutability": "view",
     "inputs": [{"name": "a", "type": "address"}], "outputs": [{"type": "uint256"}]},
]
SPAWN_ABI = [{"type": "function", "name": "spawn", "stateMutability": "nonpayable",
              "inputs": [{"name": "name", "type": "string"}], "outputs": [{"type": "uint256"}]},
             {"type": "function", "name": "stop", "stateMutability": "nonpayable",
              "inputs": [{"name": "id", "type": "uint256"}], "outputs": []}]
CLAIM_ABI = [
    {"type": "function", "name": "claim", "stateMutability": "nonpayable", "inputs": [
        {"name": "account", "type": "address"}, {"name": "epoch", "type": "uint64"},
        {"name": "amount", "type": "uint256"}, {"name": "proof", "type": "bytes32[]"}], "outputs": []},
    {"type": "function", "name": "deposit", "stateMutability": "payable", "inputs": [], "outputs": []},
]


def _w3_or_skip():
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    try:
        from web3 import Web3
        w3 = Web3(Web3.HTTPProvider(RPC, request_kwargs={"timeout": 5}))
        if not w3.is_connected() or not DEPLOY.exists():
            pytest.skip("no local Hardhat chain")
        return w3
    except Exception:
        pytest.skip("no local Hardhat chain")


def test_full_chain_flow(site, tmp_path):  # noqa: F811
    w3 = _w3_or_skip()
    dep = json.loads(DEPLOY.read_text())
    accts = [w3.eth.account.from_key(k) for k in KEYS]
    deployer, alice, bob = accts
    token = w3.eth.contract(address=dep["token"], abi=ERC20_ABI)
    reg = w3.eth.contract(address=dep["registry"], abi=SPAWN_ABI + chain.REGISTRY_ABI)
    dist = w3.eth.contract(address=dep["distributor"], abi=CLAIM_ABI + chain.DISTRIBUTOR_ABI)
    cost = int(dep["spawnCost"])
    send = lambda fn, k, value=0: chain._send(w3, fn, k) if not value else _send_value(w3, fn, k, value)

    # 1) Users get tokens and start crawlers (alice two, bob one)
    start_block = w3.eth.block_number
    send(token.functions.transfer(alice.address, 2 * cost), KEYS[0])
    send(token.functions.transfer(bob.address, cost), KEYS[0])
    send(token.functions.approve(dep["registry"], 2 * cost), KEYS[1])
    suffix = str(w3.eth.block_number)  # unique names so the test can run again
    send(reg.functions.spawn(f"alice-a{suffix}"), KEYS[1])
    send(reg.functions.spawn(f"alice-b{suffix}"), KEYS[1])
    send(token.functions.approve(dep["registry"], cost), KEYS[2])
    send(reg.functions.spawn(f"bob-{suffix}"), KEYS[2])
    burned = cost * int(dep["burnBps"]) // 10_000
    assert token.functions.balanceOf("0x000000000000000000000000000000000000dEaD").call() >= 3 * burned
    assert token.functions.balanceOf(dep["registry"]).call() >= 3 * (cost - burned)  # the 90% stake

    # 2) Server sync
    s = Settings(); s.data_dir = tmp_path / "data"; s.ensure_dirs()
    s.chrome_path = shutil.which("google-chrome") or None
    s.per_domain_delay_s = 0.0; s.min_words = 60
    store = Store(s.db_path)
    added = chain.sync_spawns(store, RPC, dep["registry"], start_block)
    assert [a["name"] for a in added] == [f"alice-a{suffix}", f"alice-b{suffix}", f"bob-{suffix}"]
    bob_chain_id = added[2]["id"]
    assert chain.sync_spawns(store, RPC, dep["registry"], start_block) == []  # safe to repeat
    regs = store.registered_crawlers()
    assert len(regs) == 3 and all(r["id"].startswith("x") for r in regs)

    # 3) ML-DSA-65 keys; hashes are written on chain
    keys = chain.register_keys(store, RPC, dep["registry"], KEYS[0])
    assert len(keys) == 3
    for r in regs:
        onchain = reg.functions.crawler(r["chain_id"]).call()[4]  # pqKeyHash
        pk = bytes(store.query("SELECT pk FROM crawler_keys WHERE crawler_id=?", (r["id"],))[0]["pk"])
        assert len(pk) == 1952 and onchain == chain.keccak(pk)
    assert chain.register_keys(store, RPC, dep["registry"], KEYS[0]) == []

    # 3b) bob stops his crawler: the server drops it from the turns on sync
    send(reg.functions.stop(bob_chain_id), KEYS[2])
    assert chain.sync_spawns(store, RPC, dep["registry"]) == [{"event": "stopped", "id": bob_chain_id}]
    assert [r["name"] for r in store.registered_crawlers()] == [f"alice-a{suffix}", f"alice-b{suffix}"]

    # 4) Crawl: 1 team crawler + 3 registered crawlers take turns on 2 browsers
    store.close()
    stats = asyncio.run(run_crawlers(s, [site + "/"], n_crawlers=1, names=["team"], same_domain_only=True,
                                     duration_s=90, include_registered=True, workers=2))
    assert stats["docs_kept"] == 5
    store = Store(s.db_path)
    by = {r["id"]: r["c"] for r in store.query("SELECT crawler_id id, COUNT(*) c FROM events GROUP BY crawler_id")}
    assert len(by) >= 3, by  # pages were spread across the team crawler and alice's two crawlers
    assert f"x{bob_chain_id}" not in by                      # the stopped crawler opened no pages

    # 5) Daily reward: documents are in today's UTC day. Move the chain clock 1 day ahead so the day has "ended".
    epoch = int(store.query("SELECT MIN(fetched_at) t FROM documents")[0]["t"]) // 86400
    w3.provider.make_request("evm_increaseTime", [86400 * 2]); w3.provider.make_request("evm_mine", [])
    pool = w3.to_wei(1.5, "ether")
    res = chain.compute_rewards(store, epoch, pool, s.data_dir / "rewards",
                                network_chain_id=w3.eth.chain_id, registry=dep["registry"])
    owned = [c for c in res["crawlers"]]
    if not owned:
        pytest.skip("registered crawlers kept no data in this run (the turns fell to the team crawler)")
    assert int(res["total"]) == pool
    assert all(c["owner"] == alice.address for c in owned)  # the team crawler and the stopped crawler earn nothing
    for c in owned:  # every contribution is signed with ML-DSA-65 and verifiable
        ok = chain.verify_contribution(bytes.fromhex(c["pq"]["public_key"][2:]), bytes.fromhex(c["pq"]["message"][2:]),
                                       bytes.fromhex(c["pq"]["signature"][2:]))
        assert ok and len(bytes.fromhex(c["pq"]["signature"][2:])) == 3309
    # fixture for the JS test's comparison with OpenZeppelin
    fx = Path(__file__).resolve().parent.parent / "contracts" / "test" / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    (fx / "python_rewards.json").write_text(json.dumps(res))

    # 6) Fund, post the epoch, owners claim
    _send_value(w3, dist.functions.deposit(), KEYS[0], w3.to_wei(2, "ether"))
    chain.post_epoch(RPC, dep["distributor"], KEYS[0], res)
    with pytest.raises(RuntimeError):
        chain.post_epoch(RPC, dep["distributor"], KEYS[0], res)  # the same day cannot be posted twice

    # 6a) The site's reward timing: latest deposit and latest posted day, as remembered by `chain sync`
    pool = chain.sync_pool_events(store, RPC, dep["distributor"], start_block)
    assert pool["deposit"]["amount"] == str(w3.to_wei(2, "ether"))
    assert pool["deposit"]["from"] == w3.eth.account.from_key(KEYS[0]).address
    assert pool["epoch"]["epoch"] == res["epoch"] and pool["epoch"]["total"] == res["total"]
    assert w3.eth.get_transaction_receipt(pool["epoch"]["tx"])["status"] == 1
    assert int(pool["balance"]["available"]) == w3.to_wei(2, "ether") - int(res["total"])  # left after the posted day
    assert pool["balance"]["cap"] == str(dist.functions.maxPerEpoch().call())
    again = chain.sync_pool_events(store, RPC, dep["distributor"])  # continues, nothing new
    assert {k: again[k] for k in ("deposit", "epoch")} == {k: pool[k] for k in ("deposit", "epoch")}

    # 6b) On-chain verification of the ML-DSA-65 signature (ContributionVerifier)
    if dep.get("verifier"):
        ver = w3.eth.contract(address=dep["verifier"], abi=chain.VERIFIER_ABI)
        c0 = owned[0]
        onchain_msg = ver.functions.contributionMessage(epoch, c0["crawler_id"], c0["tokens"], c0["docs"],
                                                        bytes.fromhex(res["dataset_root"][2:])).call()
        assert "0x" + onchain_msg.hex() == c0["pq"]["message"]  # Solidity rebuilds exactly what Python signed
        # A local chain has no post-quantum precompile: install the test stand-in that accepts exactly this signature.
        # The real X Layer precompile is checked against a real signature in test_xlayer_precompile_live.
        art = Path(__file__).resolve().parent.parent / "contracts" / "artifacts" / "src" / "test" / "MockMLDSA65.sol"
        code = json.loads((art / "MockMLDSA65.json").read_text())["deployedBytecode"]
        pre = "0x786C617965720000000000000000000000000100"
        w3.provider.make_request("hardhat_setCode", [pre, code])
        signed_input = bytes.fromhex(c0["pq"]["public_key"][2:]) + bytes.fromhex(c0["pq"]["signature"][2:]) + \
            bytes.fromhex(c0["pq"]["message"][2:])
        w3.provider.make_request("hardhat_setStorageAt", [pre, "0x0", "0x" + chain.keccak(signed_input).hex()])
        only = {**res, "crawlers": [c0]}
        got = chain.attest_contributions(RPC, dep["verifier"], KEYS[0], only)
        assert got[0]["tx"] and ver.functions.verified(epoch, c0["crawler_id"]).call() == onchain_msg
        assert chain.attest_contributions(RPC, dep["verifier"], KEYS[0], only)[0]["tx"] is None  # safe to repeat
    for acct, c in res["claims"].items():
        before = w3.eth.get_balance(acct)
        send(dist.functions.claim(acct, epoch, int(c["amount"]), [bytes.fromhex(p[2:]) for p in c["proof"]]), KEYS[0])
        assert w3.eth.get_balance(acct) - before == int(c["amount"])  # the deployer paid the gas, the owner received the full amount
    # 6c) `chain sync` remembers each claim, so crawler pages can link it (read back from the start block)
    claimed = chain.sync_claims(store, RPC, dep["distributor"], start_block)
    assert set(claimed) == {f"{epoch}:{acct.lower()}" for acct in res["claims"]}
    for acct, c in res["claims"].items():
        got = claimed[f"{epoch}:{acct.lower()}"]
        assert got["amount"] == c["amount"] and w3.eth.get_transaction_receipt(got["tx"])["status"] == 1
    assert chain.sync_claims(store, RPC, dep["distributor"]) == claimed  # continues, nothing new
    # 6d) every event of our contracts goes into the public activity list, once
    contracts = [dep["registry"], dep["distributor"], dep.get("verifier")]
    assert chain.sync_activity(store, RPC, contracts, start_block) > 0
    assert chain.sync_activity(store, RPC, contracts) == 0  # safe to repeat
    kinds = {r["kind"]: r["n"] for r in store.query("SELECT kind, COUNT(*) AS n FROM chain_activity GROUP BY kind")}
    assert kinds["deposited"] >= 1 and kinds["posted"] == 1 and kinds["claimed"] == len(res["claims"])
    assert kinds["spawned"] >= 2

    # 7) The API serves the owner's proofs
    from crawler.web import claims_for
    got = claims_for(s.data_dir / "rewards", alice.address.lower())
    assert all(g["epoch"] == epoch for g in got["claims"])
    assert claims_for(s.data_dir / "rewards", "not-an-address")["claims"] == []


def _send_value(w3, fn, key, value):
    acct = w3.eth.account.from_key(key)
    tx = fn.build_transaction({"from": acct.address, "nonce": w3.eth.get_transaction_count(acct.address),
                               "chainId": w3.eth.chain_id, "value": value})
    h = w3.eth.send_raw_transaction(acct.sign_transaction(tx).raw_transaction)
    assert w3.eth.wait_for_transaction_receipt(h)["status"] == 1


def test_merkle_matches_openzeppelin_layout():
    """Without a chain: a single leaf, odd/even leaf counts and proof verification."""
    from eth_utils import to_checksum_address
    accts = [to_checksum_address("0x" + f"{i:040x}") for i in range(1, 8)]
    for n in range(1, 8):
        leaves = [chain.leaf_hash(a, 20000, 10**18 * (i + 1)) for i, a in enumerate(accts[:n])]
        t = chain.MerkleTree.build(leaves)
        for lf in leaves:
            assert chain.verify_proof(t.proof(lf), t.root, lf)
        assert not chain.verify_proof(t.proof(leaves[0]), t.root, chain.leaf_hash(accts[0], 20000, 1))
    # 7-leaf sample for the JS test's comparison with OpenZeppelin StandardMerkleTree
    rows = [(a, 20000, 10**18 * (i + 1)) for i, a in enumerate(accts)]
    leaves = {a: chain.leaf_hash(a, e, amt) for a, e, amt in rows}
    t = chain.MerkleTree.build(list(leaves.values()))
    fx = Path(__file__).resolve().parent.parent / "contracts" / "test" / "fixtures"
    fx.mkdir(parents=True, exist_ok=True)
    (fx / "python_merkle_multi.json").write_text(json.dumps({
        "root": "0x" + t.root.hex(),
        "rows": [[a, e, str(amt), ["0x" + p.hex() for p in t.proof(leaves[a])]] for a, e, amt in rows]}))


# Reference vector shared with contracts/test/verifier.test.js: chain 196, registry 0x11…11, day 20815, crawler 7,
# 123456 tokens, 42 documents, dataset root 0xab…ab.
MESSAGE_VECTOR = "0x217894cfbedcad44d3b271a18c9f0d2b6096648ea5cf5bafe1da8c22e9538de4"


def test_contribution_message_vector():
    msg = chain.contribution_message(196, "0x" + "11" * 20, 20815, 7, 123456, 42, "0x" + "ab" * 32)
    assert "0x" + msg.hex() == MESSAGE_VECTOR
    # every field changes the message (no field is silently dropped)
    base = (196, "0x" + "11" * 20, 20815, 7, 123456, 42, "0x" + "ab" * 32)
    alts = [1952, "0x" + "22" * 20, 20816, 8, 123457, 43, "0x" + "cd" * 32]
    for i, alt in enumerate(alts):
        args = list(base)
        args[i] = alt
        assert chain.contribution_message(*args) != msg


@pytest.mark.skipif(not os.environ.get("OKRAWL_LIVE_TESTS"), reason="set OKRAWL_LIVE_TESTS=1 to call X Layer's RPC")
@pytest.mark.parametrize("rpc", ["https://rpc.xlayer.tech", "https://testrpc.xlayer.tech"])
def test_xlayer_precompile_live(rpc):
    """Our dilithium-py ML-DSA-65 signatures are accepted by X Layer's real precompile (read-only eth_call)."""
    from web3 import Web3
    w3 = Web3(Web3.HTTPProvider(rpc, request_kwargs={"timeout": 30}))
    pre = "0x786C617965720000000000000000000000000100"
    mldsa = chain._mldsa()
    pk, sk = mldsa.keygen()
    msg = chain.contribution_message(196, "0x" + "11" * 20, 20815, 7, 123456, 42, "0x" + "ab" * 32)
    sig = mldsa.sign(sk, msg)
    bad = bytearray(sig)
    bad[100] ^= 1

    def call(data: bytes) -> bytes:
        return bytes(w3.eth.call({"to": pre, "data": "0x" + data.hex(), "gas": 2_000_000}))

    assert call(pk + sig + msg) == (1).to_bytes(32, "big")
    assert call(pk + bytes(bad) + msg) == bytes(32)
