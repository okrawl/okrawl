"""Crawls a local test site with a real Chromium and checks every decision."""
import asyncio
import functools
import gzip
import json
import os
import shutil
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from crawler.config import Settings
from crawler.export import export_dataset
from crawler.store import Store
from crawler.worker import run_crawlers
from tests.make_site import build


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def _serve(root: Path):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(root)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("site")
    build(root)
    srv, url = _serve(root)
    yield url
    srv.shutdown()


@pytest.fixture(scope="module")
def site2(tmp_path_factory):
    """A different domain (port) and different content, so a second crawler gets work too."""
    from tests.make_site import page
    root = tmp_path_factory.mktemp("site2")
    (root / "index.html").write_text(page("Ethereum gas explained", (
        "Every Ethereum transaction pays gas fees in ETH. Since EIP-1559 the base fee is burned and users add "
        "a priority tip for validators. Gas limits cap how much computation a block can contain, and the mempool "
        "orders pending transactions by tip. Layer 2 rollups like Arbitrum and the OP Stack chains compress "
        "transactions and post them to Ethereum, which cuts gas fees for smart contract calls, ERC-20 transfers "
        "and NFT mints. Wallets such as MetaMask estimate gas automatically, but a stuck transaction can be "
        "replaced by sending a new one with the same nonce and a higher fee. Solidity developers reduce gas by "
        "packing storage slots and avoiding loops over unbounded arrays in their smart contracts.")))
    (root / "robots.txt").write_text("User-agent: *\nAllow: /\n")
    srv, url = _serve(root)
    yield url
    srv.shutdown()


def test_full_crawl(site, site2, tmp_path):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    s = Settings()
    s.data_dir = tmp_path / "data"
    s.chrome_path = shutil.which("google-chrome") or None
    s.per_domain_delay_s = 0.0
    s.min_words = 60

    stats = asyncio.run(run_crawlers(s, [site + "/", site2 + "/"], n_crawlers=3, names=["alpha", "beta", "gamma"],
                                     owner="0x000000000000000000000000000000000000dEaD", same_domain_only=True,
                                     duration_s=90))
    store = Store(s.db_path)
    ev = {r["url"].replace(site, ""): r["outcome"] for r in store.query("SELECT url, outcome FROM events") if r["url"].startswith(site)}
    assert store.query("SELECT outcome FROM events WHERE url=?", (site2 + "/",))[0]["outcome"] == "kept"
    print(json.dumps(ev, indent=2))

    assert ev["/"] == "kept"
    assert ev["/docs/rollup.html"] == "kept"                 # utm parameter removed
    assert ev["/docs/whitepaper.pdf"] == "kept"              # PDF okundu
    assert ev["/docs/spa.html"] == "kept"                    # JavaScript-rendered content was read
    assert ev["/misc/sourdough.html"] == "offtopic"
    assert ev["/misc/football.html"] == "offtopic"
    assert ev["/docs/thin.html"] == "thin"
    assert ev["/private/secret.html"] == "robots"            # robots.txt'e uyuldu
    assert "/misc/pizza.html" not in ev                      # no branching from the off-topic page
    assert "/login" not in ev and "/assets/logo.png" not in ev

    # only one of the three AMM copies may be kept
    amm = [ev[u] for u in ("/blog/amm.html", "/blog/amm-copy.html", "/blog/amm-near.html")]
    assert amm.count("kept") == 1, amm
    assert sorted(o for o in amm if o != "kept") in (["duplicate", "near_duplicate"], ["near_duplicate", "near_duplicate"]), amm

    # several crawlers worked at once on different domains
    assert sum(1 for c in stats["crawlers"] if c["docs"] > 0) >= 2, stats["crawlers"]

    # export + manifest
    m = export_dataset(store, s.data_dir / "shards", shard_max_docs=2, version="v0")
    assert m["docs"] == stats["docs_kept"] == 6
    assert len(m["shards"]) == 3 and len(m["merkle_root"]) == 64
    with gzip.open(s.data_dir / "shards" / m["shards"][0]["file"], "rt") as f:
        first = json.loads(f.readline())
    assert first["text"] and first["sha256"]
    pdf = store.query("SELECT text FROM documents WHERE kind='pdf'")[0]["text"]
    assert "ML-DSA-65" in pdf and "Merkle root" in pdf


def test_monitor_api(site, tmp_path):
    """Live site server: stats, events, crawler detail, SSE and path traversal protection."""
    import urllib.request
    from crawler.web import serve
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost"
    s = Settings(); s.data_dir = tmp_path / "data"; s.chrome_path = shutil.which("google-chrome") or None
    s.per_domain_delay_s = 0.0; s.min_words = 60
    asyncio.run(run_crawlers(s, [site + "/"], n_crawlers=2, names=["a", "b"], same_domain_only=True, duration_s=60))
    srv = serve(s.db_path, "127.0.0.1", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    get = lambda p: op.open(base + p, timeout=10)
    try:
        st = json.load(get("/api/stats"))
        assert st["docs_kept"] == 5 and st["dataset_tokens"] > 0 and len(st["models"]) == 4
        assert abs(sum(c["share"] for c in st["crawlers"]) - 1) < 0.01
        evs = json.load(get("/api/events?limit=5"))
        assert len(evs) == 5 and evs[0]["id"] < evs[-1]["id"]
        assert "detail" not in evs[0]                          # internal error details do not leak
        kept = [e for e in json.load(get("/api/events?limit=200")) if e["outcome"] == "kept"]
        assert kept and all(e["excerpt"] and len(e["excerpt"]) <= 421 for e in kept)   # a short excerpt, not the full text
        assert any("liquidity pool" in e["terms"] or "ethereum" in e["terms"] for e in kept)
        g = json.load(get("/api/graph"))                        # network map: site nodes linked to the hub
        assert g["nodes"] and all(n["pages"] > 0 for n in g["nodes"])
        assert any(a == "" for a, _ in g["edges"])
        assert json.load(get("/api/events?after=" + str(evs[-1]["id"]))) == []
        cid = st["crawlers"][0]["id"]
        det = json.load(get(f"/api/crawlers/{cid}"))
        assert det["rank"] == 1 and det["team"] is True and det["crawlers"] == len(st["crawlers"])
        assert det["sites_read"] >= det["sites_kept"] >= 1 and det["top_sites"][0]["docs"] >= 1
        assert sum(det["outcomes"].values()) == det["pages"] and det["first_page"] <= det["last_page"]
        assert b"crawler-page" in get("/crawler.html").read()
        assert b"OKrawl" in get("/").read()
        for bad in ("/../crawler/web.py", "/%2e%2e/crawler/web.py", "/fonts/../../crawler/web.py"):
            try:
                get(bad); assert False, bad
            except urllib.error.HTTPError as e:
                assert e.code == 404
        # a hidden crawler disappears from the leaderboard, the feed and its detail page; totals keep its data
        from crawler.web import ReadOnlyDB
        hid = ReadOnlyDB(s.db_path, (cid,))
        assert cid not in [c["id"] for c in hid.stats()["crawlers"]] and hid.stats()["docs_kept"] == st["docs_kept"]
        assert all(e["crawler"] != cid for e in hid.events(0, 200))
        assert hid.crawler(cid) is None
        r = get("/api/stream?after=0")
        assert r.headers["Content-Type"] == "text/event-stream"
        first = r.readline().decode()
        assert first.startswith("event: page")
        r.close()
    finally:
        srv.shutdown()


def test_fetcher_recovers_from_a_crashed_tab(site, tmp_path):
    """A crashed tab used to fail every later page at once; now the page is retried on a fresh tab."""
    from crawler.fetcher import BrowserPool, Fetcher

    async def go():
        s = Settings(); s.data_dir = tmp_path
        pool = BrowserPool(s); await pool.start()
        try:
            f = Fetcher(await pool.new_context(), s)
            assert (await f.fetch(site + "/")).status == 200
            assert f.page.url == "about:blank"          # left the page after reading it
            try:
                await f.page.goto("chrome://crash", timeout=5000)
            except Exception:  # noqa: BLE001
                pass
            for _ in range(50):                          # the crash event arrives a moment later
                if f._crashed:
                    break
                await asyncio.sleep(0.1)
            assert f._crashed
            res = await f.fetch(site + "/")              # crashed tab: retried on a new one
            assert res.status == 200 and res.html
            assert (await f.fetch(site + "/")).status == 200
            await f.close()
        finally:
            await pool.stop()
    asyncio.run(go())
