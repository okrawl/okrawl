"""Command line:

    python -m crawler run --seeds seeds.txt --crawlers 4 --max-pages 200
    python -m crawler stats
    python -m crawler export --version v1
    python -m crawler sample --n 3
    python -m crawler reclean 2027-01-01 [--apply]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path

from .config import Settings
from .export import export_dataset
from .store import Store
from .worker import run_crawlers


def _seeds(path: str) -> list[str]:
    lines = Path(path).read_text().splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="crawler")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the crawlers")
    r.add_argument("--seeds", required=True, help="one seed URL per line")
    r.add_argument("--crawlers", type=int, default=2)
    r.add_argument("--names", default=None, help="comma-separated crawler names")
    r.add_argument("--owner", default=None, help="the crawler owner's X Layer address (0x...)")
    r.add_argument("--max-pages", type=int, default=None, help="page limit per crawler")
    r.add_argument("--duration", type=float, default=None, help="time limit in seconds")
    r.add_argument("--same-domain", action="store_true", help="stay on the seed domains")
    r.add_argument("--no-robots", action="store_true", help="ignore robots.txt (only for your own test site)")
    r.add_argument("--include-registered", action="store_true", help="also run crawlers started on chain by burning tokens")
    r.add_argument("--workers", type=int, default=None, help="number of open browsers; crawlers take turns using them")

    ch = sub.add_parser("chain", help="X Layer: crawler sync, ML-DSA keys, daily rewards")
    chs = ch.add_subparsers(dest="chain_cmd", required=True)
    c1 = chs.add_parser("sync", help="add new crawlers started on chain")
    c1.add_argument("--start-block", type=int, default=int(os.environ.get("OKRAWL_START_BLOCK") or 0),
                    help="first block to scan on the first sync: the registry's deployment block (env OKRAWL_START_BLOCK)")
    chs.add_parser("keys", help="create ML-DSA-65 keys for new crawlers and write their hashes on chain")
    c3 = chs.add_parser("rewards", help="compute the reward tree for one day")
    c3.add_argument("--day", required=True, help="UTC day, e.g. 2026-12-28")
    c3.add_argument("--pool", required=True, help="OKB to distribute (40%% of the day's trading fee income), e.g. 1.25; or 'auto' (the contract's pool, up to the cap)")
    c4 = chs.add_parser("post", help="post a computed reward tree to RewardDistributor")
    c4.add_argument("--day", required=True)
    c6 = chs.add_parser("leaves", help="save a posted day's document hashes for okrawl.fun/verify (checks them against "
                                       "the day's dataset root first)")
    c6.add_argument("--day", required=True, help="UTC day, YYYY-MM-DD")
    c5 = chs.add_parser("attest", help="verify a posted day's ML-DSA-65 signatures on chain (ContributionVerifier)")
    c5.add_argument("--day", required=True)
    chs.add_parser("daily", help="compute and post yesterday's rewards from the pooled OKB, then verify the signatures "
                                 "on chain (for the timer)")

    sv = sub.add_parser("serve", help="serve the live site and API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--allow-origin", action="append", default=[],
                    help="origin allowed when the site is on another domain, e.g. https://okrawl.fun (repeatable)")

    ul = sub.add_parser("unlist", help="take listing pages (tags, authors, categories) out of the dataset")
    ul.add_argument("--apply", action="store_true", help="change the database (stop the crawler first)")
    rc = sub.add_parser("reclean", help="apply the quality rules to a not-yet-posted day's earlier pages")
    rc.add_argument("day", help="UTC day, YYYY-MM-DD")
    rc.add_argument("--apply", action="store_true", help="change the database (stop the crawler first)")
    sub.add_parser("stats", help="summary statistics")
    e = sub.add_parser("export", help="split the dataset into shards and write a manifest")
    e.add_argument("--version", required=True)
    s = sub.add_parser("sample", help="show sample stored documents")
    s.add_argument("--n", type=int, default=3)

    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(asctime)s %(message)s",
                        datefmt="%H:%M:%S")
    st = Settings()
    if a.data_dir:
        st.data_dir = Path(a.data_dir)
    st.ensure_dirs()

    if a.cmd == "run":
        if a.no_robots:
            st.respect_robots = False
        stats = asyncio.run(run_crawlers(
            st, _seeds(a.seeds), a.crawlers, a.names.split(",") if a.names else None, a.owner,
            a.max_pages, a.same_domain, a.duration, a.include_registered, a.workers,
        ))
        print(json.dumps(stats, indent=2, ensure_ascii=False))
    elif a.cmd == "serve":
        from .web import serve
        Store(st.db_path).close()  # create the schema if the database does not exist
        # OKRAWL_HIDDEN_CRAWLERS: comma-separated crawler ids to leave off the public site (e.g. x1)
        hidden = tuple(x.strip() for x in os.environ.get("OKRAWL_HIDDEN_CRAWLERS", "").split(",") if x.strip())
        srv = serve(st.db_path, a.host, a.port, allow_origins=tuple(a.allow_origin), hidden_crawlers=hidden,
                    registry=os.environ.get("OKRAWL_REGISTRY") or None,
                    distributor=os.environ.get("OKRAWL_DISTRIBUTOR") or None)
        print(f"OKrawl live site: http://{a.host}:{a.port}/")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
    elif a.cmd == "chain":
        return _chain(a, st)
    elif a.cmd == "unlist":
        from .unlist import unlist
        res = unlist(Store(st.db_path), a.apply, st.data_dir)
        print(json.dumps(res, indent=2))
    elif a.cmd == "reclean":
        from .pipeline import Pipeline
        from .reclean import reclean_day
        from .relevance import RelevanceFilter
        store = Store(st.db_path)
        res = reclean_day(store, Pipeline(store, st, RelevanceFilter(None, st.llm_band)), st, a.day, a.apply,
                          st.data_dir)
        store.close()
        print(json.dumps(res["summary"], indent=2))
        for r in sorted(res["record"], key=lambda r: -r["est_tokens"])[:40]:
            print(f"  {r['outcome']:12s} {r['est_tokens']:>9,} -> {r['tokens_after']:>9,}  {r['crawler'] or '?':12s} {r['url'][:90]}")
        print("APPLIED" if a.apply else "report only (add --apply to change the database)")
    elif a.cmd == "stats":
        store = Store(st.db_path)
        print(json.dumps(store.stats(), indent=2, ensure_ascii=False))
    elif a.cmd == "export":
        store = Store(st.db_path)
        m = export_dataset(store, st.data_dir / "shards", st.shard_max_docs, a.version)
        print(json.dumps({k: v for k, v in m.items() if k != "shards"} | {"shards": len(m["shards"])},
                         indent=2, ensure_ascii=False))
    elif a.cmd == "sample":
        store = Store(st.db_path)
        for row in store.query("SELECT url, title, relevance, judge, substr(text,1,400) t FROM documents "
                               "ORDER BY RANDOM() LIMIT ?", (a.n,)):
            print(f"--- {row['url']}  [{row['relevance']:.2f} {row['judge']}]\n{row['title']}\n{row['t']}...\n")
    return 0


def _need(*names: str) -> list[str]:
    vals = [os.environ.get(n) for n in names]
    missing = [n for n, v in zip(names, vals) if not v]
    if missing:
        raise SystemExit("missing environment variable: " + ", ".join(missing))
    return vals


def _chain(a, st: Settings) -> int:
    from decimal import Decimal
    from . import chain
    store = Store(st.db_path)
    out_dir = st.data_dir / "rewards"
    if a.chain_cmd == "sync":
        rpc, reg = _need("XLAYER_RPC", "OKRAWL_REGISTRY")
        print(json.dumps(chain.sync_spawns(store, rpc, reg, a.start_block), indent=2))
        dist = os.environ.get("OKRAWL_DISTRIBUTOR")
        if dist:  # latest deposit and reward day, for the timing panel on bots.html
            try:
                chain.sync_pool_events(store, rpc, dist, a.start_block)
            except Exception as e:  # never block the crawler sync and key registration that follow
                print(f"pool events not synced: {e}", file=sys.stderr)
            try:  # who claimed which day, for the crawler pages
                chain.sync_claims(store, rpc, dist, a.start_block)
            except Exception as e:
                print(f"claims not synced: {e}", file=sys.stderr)
            try:  # every event of our contracts, for the public activity list on the home page
                chain.sync_activity(store, rpc, [reg, dist, os.environ.get("OKRAWL_VERIFIER")], a.start_block)
            except Exception as e:
                print(f"activity not synced: {e}", file=sys.stderr)
    elif a.chain_cmd == "keys":
        rpc, reg, key = _need("XLAYER_RPC", "OKRAWL_REGISTRY", "OKRAWL_OPERATOR_KEY")
        print(json.dumps(chain.register_keys(store, rpc, reg, key), indent=2))
    elif a.chain_cmd == "rewards":
        if a.pool == "auto":
            rpc, dist = _need("XLAYER_RPC", "OKRAWL_DISTRIBUTOR")
            pool_wei = chain.auto_pool(rpc, dist)
        else:
            pool_wei = int(Decimal(a.pool) * 10**18)
        rpc, reg = _need("XLAYER_RPC", "OKRAWL_REGISTRY")
        res = chain.compute_rewards(store, chain.utc_day_number(a.day), pool_wei, out_dir,
                                    network_chain_id=chain.network_chain_id(rpc), registry=reg)
        print(json.dumps({k: res[k] for k in ("day", "epoch", "total", "rewards_root", "dataset_root")}
                         | {"owners": len(res["claims"]), "crawlers": len(res["crawlers"])}, indent=2))
    elif a.chain_cmd == "post":
        rpc, dist, key = _need("XLAYER_RPC", "OKRAWL_DISTRIBUTOR", "OKRAWL_OPERATOR_KEY")
        path = out_dir / f"{chain.utc_day_number(a.day)}.json"
        data = json.loads(path.read_text())
        tx = chain.post_epoch(rpc, dist, key, data)
        chain.mark_posted(path, data, tx)
        print("tx:", tx)
    elif a.chain_cmd == "leaves":
        epoch = chain.utc_day_number(a.day)
        data = json.loads((out_dir / f"{epoch}.json").read_text())
        path = chain.write_day_leaves(out_dir, epoch, chain.day_leaves(store, epoch), data["dataset_root"])
        print(f"saved {path}")
    elif a.chain_cmd == "attest":
        rpc, ver, key = _need("XLAYER_RPC", "OKRAWL_VERIFIER", "OKRAWL_OPERATOR_KEY")
        data = json.loads((out_dir / f"{chain.utc_day_number(a.day)}.json").read_text())
        print(json.dumps(chain.attest_contributions(rpc, ver, key, data), indent=2))
    elif a.chain_cmd == "daily":
        import time as _t
        rpc, dist, reg, key = _need("XLAYER_RPC", "OKRAWL_DISTRIBUTOR", "OKRAWL_REGISTRY", "OKRAWL_OPERATOR_KEY")
        epoch = int(_t.time()) // 86400 - 1
        pool_wei = chain.auto_pool(rpc, dist)
        if pool_wei == 0:
            print("pool is empty: the treasury has not deposited the crawlers' share yet, nothing to distribute today")
            return 0
        res = chain.compute_rewards(store, epoch, pool_wei, out_dir,
                                    network_chain_id=chain.network_chain_id(rpc), registry=reg)
        if not res.get("rewards_root"):
            print(f"{res['day']}: registered crawlers added no data, nothing to distribute")
            return 0
        tx = chain.post_epoch(rpc, dist, key, res)
        chain.mark_posted(out_dir / f"{epoch}.json", res, tx)
        out = {"day": res["day"], "total": res["total"], "owners": len(res["claims"]), "tx": tx}
        ver = os.environ.get("OKRAWL_VERIFIER")
        if ver:  # the reward is already posted; a failed verification must not undo it, so report and go on
            try:
                out["verified"] = chain.attest_contributions(rpc, ver, key, res)
            except Exception as e:  # noqa: BLE001
                out["verify_error"] = str(e)
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
