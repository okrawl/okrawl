import numpy as np

from crawler.dedupe import MinHasher, sha256_text
from crawler.export import merkle_root
from crawler.relevance import lexicon_score
from crawler.urls import normalize, priority_for, is_crawlable

from tests.make_site import AMM, COOKING, FOOTBALL, ROLLUP


def test_normalize_strips_tracking_and_fragment():
    assert normalize("HTTPS://Docs.Example.com//a/b?utm_source=x&id=3#top") == "https://docs.example.com/a/b?id=3"
    assert normalize("/x", "https://a.com/b/") == "https://a.com/x"
    assert normalize("mailto:a@b.c") is None


def test_crawlable_filters():
    assert not is_crawlable("https://a.com/logo.png")
    assert not is_crawlable("https://a.com/login")
    assert is_crawlable("https://a.com/docs/intro")


def test_share_links_and_social_sites_are_skipped():
    for u in ("https://www.pinterest.com/pin/create/button/?url=https://a.com",
              "https://www.linkedin.com/shareArticle?mini=true&url=https://a.com",
              "https://www.facebook.com/sharer/sharer.php?u=https://a.com",
              "https://blog.example.org/post/?share=twitter",
              "https://news.example.org/sharer.php?u=x",
              "https://x.com/okrawl", "https://mobile.twitter.com/a", "https://m.youtube.com/watch?v=1",
              "https://t.me/okrawl", "https://discord.gg/abc", "https://apps.apple.com/app/id1",
              "https://etherscan.io/address/0x0", "https://hoodi.etherscan.io/tx/0x1",
              "https://chatgpt.com/?q=Summarize+https://a.com", "https://chat.example.ai/new?q=explain",
              "https://www.perplexity.ai/search?q=okb", "https://www.perplexity.ai/search/new?q=a",
              "https://chat.openai.com/?prompt=hi", "https://grok.com/?q=a", "https://gemini.google.com/app",
              "https://www.google.com/search?q=okrawl", "https://dune.com/search?tab=dashboards&q=tags%3ADEX",
              "https://www.edx.org/learn/blockchain/some-course", "https://edx.org/learn/computer-science"):
        assert not is_crawlable(u), u
    for u in ("https://docs.uniswap.org/concepts/overview", "https://github.com/okx/xlayer-reth",
              "https://blog.example.org/shares-and-supply", "https://ethresear.ch/t/a-post/123",
              "https://notx.com/docs", "https://web3.okx.com/xlayer/docs",
              "https://www.gemini.com/cryptopedia/what-is-a-rollup", "https://www.edx.org/",
              "https://docs.example.org/?page=2", "https://a.com/faq?topic=staking",
              # whole parameter names only: faq=, freq=, seq=, subquery=, research= are not search links
              "https://a.com/help?faq=staking", "https://a.com/x?freq=daily", "https://a.com/x?id=1&seq=2",
              "https://a.com/x?subquery=a", "https://a.com/x?research=zk&tab=1", "https://a.com/x?qq=1"):
        assert is_crawlable(u), u


def test_priority_prefers_docs_and_pdfs():
    assert priority_for("https://a.com/whitepaper.pdf", 1, 0.5) > priority_for("https://a.com/about", 1, 0.5)


def test_relevance_separates_crypto_from_offtopic():
    for t in (ROLLUP, AMM):
        assert lexicon_score(t).score > 0.8, lexicon_score(t)
    for t in (COOKING, FOOTBALL):
        assert lexicon_score(t).score < 0.1, lexicon_score(t)


def test_relevance_single_mention_is_not_enough():
    text = COOKING + " My friend paid for the flour with bitcoin."
    assert lexicon_score(text).score < 0.35


def test_exact_hash_ignores_whitespace_and_case():
    assert sha256_text("Hello   World\n") == sha256_text("hello world")


def test_minhash_near_duplicate():
    mh = MinHasher(128)
    a, b = mh.signature(AMM), mh.signature(AMM.replace("popularized", "made famous") + " Syndicated.")
    c = mh.signature(COOKING)
    assert MinHasher.jaccard(a, b) > 0.8
    assert MinHasher.jaccard(a, c) < 0.1
    assert np.array_equal(MinHasher.from_bytes(MinHasher.to_bytes(a)), a)


def test_merkle_root_deterministic():
    leaves = ["00" * 32, "11" * 32, "22" * 32]
    assert merkle_root(leaves) == merkle_root(list(leaves))
    assert merkle_root(leaves) != merkle_root(leaves[:2])


def test_rewards_earned_add_up_and_ignore_unposted_and_other_networks(tmp_path):
    import json
    from crawler.store import Store
    from crawler.web import ReadOnlyDB, claims_for
    st = Store(tmp_path / "crawl.sqlite")
    st.upsert_crawler("team1", "satoshi")
    st.upsert_crawler("x1", "alice", "0x" + "a" * 40)
    st.execute("UPDATE crawlers SET chain_id=1 WHERE id='x1'")
    st.close()
    reg, other = "0x" + "1" * 40, "0x" + "2" * 40
    (tmp_path / "rewards").mkdir()

    def day(epoch, registry, amount, posted):
        data = {"epoch": epoch, "day": f"d{epoch}", "registry": registry, "total": str(amount),
                "crawlers": [{"crawler_id": 1, "tokens": 10, "reward": str(amount)}],
                "claims": {"0x" + "a" * 40: {"amount": str(amount), "proof": []}}}
        if posted:
            data["posted_tx"] = "0xabc"
        (tmp_path / "rewards" / f"{epoch}.json").write_text(json.dumps(data))

    day(1, reg, 3 * 10**17, True)
    day(2, reg, 2 * 10**17, True)
    day(3, reg, 9 * 10**17, False)    # computed, never posted: not earned
    day(4, other, 7 * 10**17, True)   # another network (e.g. the testnet rehearsal): ignored
    db = ReadOnlyDB(tmp_path / "crawl.sqlite", registry=reg)
    s = db.stats()
    by = {c["name"]: c for c in s["crawlers"]}
    assert by["alice"]["earned"] == str(5 * 10**17) and by["satoshi"]["earned"] is None
    assert s["rewards"] == {"earned": str(5 * 10**17), "days": 2}
    assert [d["day"] for d in db.crawler("x1")["reward_days"]] == ["d2", "d1"]
    assert db.crawler("team1")["reward_days"] == []
    assert [c["epoch"] for c in claims_for(tmp_path / "rewards", "0x" + "a" * 40, reg)["claims"]] == [1, 2, 3]


def test_pool_events_api_reads_this_distributor_only(tmp_path):
    import json
    from crawler.store import Store
    from crawler.web import ReadOnlyDB
    dist = "0x" + "B" * 40
    st = Store(tmp_path / "crawl.sqlite")
    st.meta_set(f"pool:{dist.lower()}", json.dumps({"deposit": {"tx": "0x" + "1" * 64, "amount": "5"}}))
    st.meta_set(f"pool-sync:{dist.lower()}", "101")
    st.meta_set(f"pool:{'0x' + 'c' * 40}", json.dumps({"epoch": {"tx": "0x" + "2" * 64}}))
    st.close()
    got = ReadOnlyDB(tmp_path / "crawl.sqlite", distributor=dist).pool_events()
    assert got == {"deposit": {"tx": "0x" + "1" * 64, "amount": "5"}, "synced_block": 100}
    assert ReadOnlyDB(tmp_path / "crawl.sqlite").pool_events() == {}


def test_today_estimate_splits_the_capped_pool_like_compute_rewards(tmp_path):
    import json
    from crawler.store import Store
    from crawler.web import ReadOnlyDB
    dist = "0x" + "b" * 40
    noon = 20818 * 86400 + 12 * 3600
    st = Store(tmp_path / "crawl.sqlite")
    st.upsert_crawler("team1", "satoshi")
    st.upsert_crawler("x1", "alice", "0x" + "a" * 40)
    st.upsert_crawler("x2", "bob", "0x" + "c" * 40)
    st.execute("UPDATE crawlers SET chain_id=CAST(substr(id, 2) AS INTEGER) WHERE id LIKE 'x%'")
    for i, (cid, tok, ts) in enumerate([("x1", 300, noon - 60), ("x2", 100, noon - 30), ("team1", 999, noon),
                                        ("x2", 500, noon - 86400)]):  # the last one is from yesterday
        st.execute("INSERT INTO documents (url, domain, kind, text, words, est_tokens, relevance, judge, sha256, "
                   "crawler_id, fetched_at) VALUES (?, 'a.io', 'html', 't', 1, ?, 1, 'lexicon', ?, ?, ?)",
                   (f"https://a.io/{i}", tok, str(i), cid, ts))
    st.meta_set(f"pool:{dist}", json.dumps({"balance": {"available": str(8 * 10**18), "cap": str(5 * 10**18),
                                                        "block": 1, "time": noon - 100}}))
    st.close()
    db = ReadOnlyDB(tmp_path / "crawl.sqlite", distributor=dist)
    est = db.estimate(noon)
    assert est["pool"] == str(5 * 10**18) and est["tokens"] == 400 and est["day"] == "2026-12-31"
    assert est["per"]["x1"]["reward"] == str(375 * 10**16) and est["per"]["x2"]["reward"] == str(125 * 10**16)
    assert "team1" not in est["per"]
    assert db.estimate(noon + 3600) is None              # pool reading older than 30 minutes
    assert db.estimate(20819 * 86400 + 600) is None      # first minutes of a day: the nightly run is paying out
    assert ReadOnlyDB(tmp_path / "crawl.sqlite").estimate(noon) is None  # no distributor configured


def test_crawler_page_lists_owner_link_key_and_same_wallet_crawlers(tmp_path):
    from crawler.store import Store
    from crawler.web import ReadOnlyDB
    alice, bob = "0x" + "a" * 40, "0x" + "b" * 40
    st = Store(tmp_path / "crawl.sqlite")
    st.upsert_crawler("team1", "satoshi")
    for cid, name, owner in (("x1", "one", alice), ("x2", "two", alice), ("x3", "bobs", bob), ("tx1", "old", alice)):
        st.upsert_crawler(cid, name, owner)
    st.execute("UPDATE crawlers SET chain_id=CAST(substr(id, length(id)) AS INTEGER) WHERE id != 'team1'")
    st.execute("INSERT INTO crawler_keys (crawler_id, pk, sk, key_hash, registered, created_at) "
               "VALUES ('x1', x'00', x'00', ?, 1, 0)", ("0x" + "c" * 64,))
    st.close()
    db = ReadOnlyDB(tmp_path / "crawl.sqlite", hidden=("tx1",), registry="0x" + "1" * 40)
    c = db.crawler("x1")
    assert c["owner_address"] == alice and c["key_hash"] == "0x" + "c" * 64 and c["key_on_chain"] is True
    assert [o["name"] for o in c["same_owner"]] == ["two"]          # not itself, not bob's, not hidden ones
    assert c["registry"] == "0x" + "1" * 40
    t = db.crawler("team1")
    assert t["owner_address"] is None and t["same_owner"] == [] and t["key_hash"] is None
    assert db.crawler("x3")["same_owner"] == []


def test_crawler_reward_days_link_the_posting_and_the_owners_claim(tmp_path):
    """A paid day shows its posting transaction and, once the owner claimed that day, the claim transaction; the
    claim is per wallet and day, so it shows on every crawler of that wallet."""
    import json
    from crawler.store import Store
    from crawler.web import ReadOnlyDB
    alice, reg, dist = "0x" + "a" * 40, "0x" + "1" * 40, "0x" + "d" * 40
    st = Store(tmp_path / "crawl.sqlite")
    for cid, name in (("x1", "one"), ("x2", "two")):
        st.upsert_crawler(cid, name, alice)
    st.execute("UPDATE crawlers SET chain_id=CAST(substr(id, 2) AS INTEGER)")
    st.meta_set(f"claims:{dist}", json.dumps({f"20818:{alice}": {"tx": "0x" + "e" * 64, "amount": "3"}}))
    st.close()
    rw = tmp_path / "rewards"; rw.mkdir()
    for epoch, day, posted in ((20818, "2026-12-31", "f" * 64), (20819, "2027-01-01", "0x" + "9" * 64)):
        (rw / f"{epoch}.json").write_text(json.dumps({
            "epoch": epoch, "day": day, "registry": reg, "total": "3", "posted_tx": posted,
            "crawlers": [{"crawler_id": 1, "tokens": 10, "reward": "2"}, {"crawler_id": 2, "tokens": 5, "reward": "1"}]}))
    db = ReadOnlyDB(tmp_path / "crawl.sqlite", registry=reg, distributor=dist)
    for cid in ("x1", "x2"):
        days = {d["day"]: d for d in db.crawler(cid)["reward_days"]}
        assert days["2026-12-31"]["posted_tx"] == "0x" + "f" * 64          # stored without 0x, served with it
        assert days["2026-12-31"]["claim_tx"] == "0x" + "e" * 64
        assert days["2027-01-01"]["claim_tx"] is None                      # posted, not claimed yet
    assert ReadOnlyDB(tmp_path / "crawl.sqlite", registry=reg).crawler("x1")["reward_days"][0]["claim_tx"] is None


def test_activity_totals_names_and_grouped_signature_checks(tmp_path):
    """The public activity list: totals, crawler names for claims (every crawler of the wallet) and one item per day
    for the signature checks."""
    import json
    from crawler.store import Store
    from crawler.web import ReadOnlyDB
    alice, dist, E = "0x" + "a" * 40, "0x" + "d" * 40, 10**18
    st = Store(tmp_path / "crawl.sqlite")
    for cid, name in (("x1", "one"), ("x2", "two"), ("x3", "later")):  # x3: same wallet, started after the day
        st.upsert_crawler(cid, name, alice)
    st.execute("UPDATE crawlers SET chain_id=CAST(substr(id, 2) AS INTEGER)")
    st.meta_set(f"pool:{dist}", json.dumps({"balance": {"available": str(3 * E), "cap": str(5 * E), "time": 1}}))
    rw = tmp_path / "rewards"; rw.mkdir()
    (rw / "20818.json").write_text(json.dumps({"epoch": 20818, "day": "2026-12-31", "total": str(5 * E),
        "crawlers": [{"crawler_id": 1, "owner": alice.upper().replace("0X", "0x"), "reward": str(E)},
                     {"crawler_id": 2, "owner": alice, "reward": str(E)}]}))
    rows = [("spawned", {"id": 1, "owner": alice, "name": "one", "burned": str(10**24), "staked": "0"}),
            ("spawned", {"id": 2, "owner": alice, "name": "two", "burned": str(10**24), "staked": "0"}),
            ("deposited", {"from": alice, "amount": str(8 * E)}),
            ("posted", {"epoch": 20818, "total": str(5 * E)}),
            ("verified", {"epoch": 20818, "id": 1, "tokens": "9", "docs": "1"}),
            ("verified", {"epoch": 20818, "id": 2, "tokens": "9", "docs": "1"}),
            ("claimed", {"epoch": 20818, "account": alice, "amount": str(2 * E)})]
    for i, (kind, data) in enumerate(rows):
        st.execute("INSERT INTO chain_activity VALUES (?,?,?,?,?,?,?)",
                   (f"0x{i:064x}", 0, 100 + i, 1000 + i, dist, kind, json.dumps(data)))
    st.close()
    a = ReadOnlyDB(tmp_path / "crawl.sqlite", distributor=dist).activity()
    t = a["totals"]
    assert (t["deposited"], t["posted"], t["claimed"], t["waiting"], t["pool"]) == \
        (str(8 * E), str(5 * E), str(2 * E), str(3 * E), str(3 * E))
    assert t["burned"] == str(2 * 10**24) and t["started"] == 2 and t["days"] == 1
    kinds = [it["kind"] for it in a["items"]]
    assert kinds == ["claimed", "verified", "posted", "deposited", "spawned", "spawned"]  # newest first, checks grouped
    assert [c["name"] for c in a["items"][0]["crawlers"]] == ["one", "two"]  # not "later": it earned nothing that day
    assert a["items"][1]["count"] == 2 and a["items"][1]["day"] == "2026-12-31"
    Store(tmp_path / "empty.sqlite").close()  # nothing synced yet: the site keeps the section hidden
    assert ReadOnlyDB(tmp_path / "empty.sqlite", distributor=dist).activity()["synced"] is False


def test_fetcher_replaces_its_browser_context_every_n_pages():
    import asyncio
    from dataclasses import replace

    from crawler.config import Settings
    from crawler.fetcher import Fetcher

    class Ctx:
        made = 0

        def __init__(self):
            Ctx.made += 1
            self.closed = False

        async def close(self):
            self.closed = True

    async def new_ctx():
        return Ctx()

    async def run():
        first = Ctx()
        f = Fetcher(first, replace(Settings(), recycle_pages=3), new_ctx)
        seen = []
        for _ in range(7):
            await f._recycle_if_due()
            f._used += 1
            seen.append(f.ctx)
        return first, seen

    first, seen = asyncio.run(run())
    # pages 1-3 on the first context, 4-6 on a second, 7 on a third; replaced contexts are closed
    assert seen[0] is first and seen[2] is first and seen[3] is not first
    assert seen[3] is seen[5] and seen[6] is not seen[5]
    assert first.closed and seen[3].closed and not seen[6].closed
    assert Ctx.made == 3


# ---- quality rules ----

def _q():
    from crawler import quality
    return quality


def test_junk_share_flags_address_and_hex_dumps_only():
    Q = _q()
    dump = " ".join(f"0x{i:040x} {i * 1000} 0x{i:064x}" for i in range(50))
    prose = "Rollups post their data to Ethereum, so anyone can rebuild the state and challenge a wrong result. " * 20
    assert Q.junk_share(dump) > Q.JUNK_MAX_SHARE
    assert Q.junk_share(prose) < 0.05
    assert Q.junk_share(prose + " contract 0x" + "ab" * 20) < 0.05


def test_language_rule_keeps_english_code_and_data_pages():
    Q = _q()
    en = "The bridge locks the tokens on the source chain and mints them on the other side, which is why it " * 10
    fr = "La blockchain est une technologie de stockage et de transmission des informations, qui est sans " * 10
    ru = "Блокчейн — это выстраиваемая по определённым правилам непрерывная цепочка блоков " * 10
    api = '{"jsonrpc": "2.0", "method": "eth_getBalance", "params": ["0xabc", "latest"], "id": 1}\n' * 10
    assert Q.is_english(en) and Q.is_english(api)
    assert not Q.is_english(fr) and not Q.is_english(ru)


def test_boilerplate_blocks_and_disclaimers_go_headings_and_code_stay():
    Q = _q()
    page = ("Home\nDocs\nBlog\n\nPricing\n# Intro\nReal content about rollups.\nSummary\n}\n|---|---|\n"
            "-X POST \\\nNot financial advice. Digital assets are volatile and not insured by anyone.\n"
            "We use cookies to improve your experience.")
    seen = {Q.line_key(x): 9 for x in ["Home", "Docs", "Blog", "Pricing", "Summary", "}", "|---|---|", "-X POST \\",
                                          "Not financial advice. Digital assets are volatile and not insured by anyone."]}
    text, keys = Q.strip_boilerplate(page, lambda ks: {k: seen[k] for k in ks if k in seen})
    assert text.split("\n") == ["# Intro", "Real content about rollups.", "Summary", "}", "|---|---|", "-X POST \\"]
    assert Q.line_key("Home") in keys


def test_large_page_rules_repetition_and_parts():
    Q = _q()
    assert Q.unique_shingle_share("the same legal terms apply to you in full " * 3000) < Q.REPEAT_MIN_UNIQUE
    real = "".join(f"Section {i}: validator {i} signs block {i * 7} after checking proof {i * 13}.\n\n" for i in range(20000))
    assert Q.unique_shingle_share(real) > 0.9
    parts = Q.split_parts(real)
    assert len(parts) > 1 and max(len(p) for p in parts) <= Q.PART_TOKENS * 4
    assert " ".join(parts).split() == real.split()
    assert Q.overlap_share(parts[0], Q.shingles(parts[0])) == 1.0
    assert Q.overlap_share(parts[1], Q.shingles(parts[0])) < 0.1


def _pipe(tmp_path):
    from crawler.config import Settings
    from crawler.pipeline import Pipeline
    from crawler.relevance import RelevanceFilter
    from crawler.store import Store
    from dataclasses import replace
    st = replace(Settings(), data_dir=tmp_path)
    store = Store(st.db_path)
    return store, Pipeline(store, st, RelevanceFilter(None, st.llm_band))


def _html(body):
    from crawler.fetcher import FetchResult
    return lambda url: FetchResult(url=url, status=200, content_type="text/html",
                                   html=f"<html><head><title>T</title></head><body><main>{body}</main></body></html>")


def test_pipeline_splits_long_real_text_and_rejects_repeated_and_foreign(tmp_path):
    import asyncio
    store, pipe = _pipe(tmp_path)
    crypto = ("Ethereum validators stake ETH, attest to blocks and earn rewards; a rollup posts its transaction data "
              "to Ethereum and a fraud proof or validity proof secures the bridge. ")
    import random
    rnd = random.Random(1)
    vocab = ("ethereum validator rollup bridge staking token proof block chain wallet ledger consensus slot epoch "
             "sequencer blob fee gas swap pool liquidity oracle vault yield governance").split()
    long_real = "".join("<p>" + crypto + " ".join(rnd.choice(vocab) for _ in range(60)) + ".</p>" for _ in range(3000))
    out = asyncio.run(pipe.process(_html(long_real)("https://spec.example.org/"), "c1"))
    assert out.outcome == "kept" and "split into" in out.detail
    urls = [r["url"] for r in store.query("SELECT url FROM documents ORDER BY id")]
    assert len(urls) > 1 and all(u.startswith("https://spec.example.org/#part-") for u in urls)

    # a legal archive: the same terms in 2,500 versions (the relevance score already falls with repetition, so the
    # large-page step is called directly)
    from crawler.extract import Extracted
    from crawler.relevance import Verdict
    repeated = "\n\n".join(f"Version {i}. " + crypto * 4 for i in range(2500))
    out = asyncio.run(pipe._large(_html("")("https://legal.example.org/"),
                                  Extracted("T", repeated, [], "html"), "legal.example.org", Verdict(0.9, "lexicon"),
                                  "c1", len(repeated) // 4, []))
    assert out.outcome == "repetitive"

    fr = ("<p>La blockchain Ethereum est une plateforme qui permet de créer des contrats intelligents et des jetons; "
          "les validateurs sont payés en ETH pour le staking et la preuve de participation.</p>") * 20
    out = asyncio.run(pipe.process(_html(fr)("https://fr.example.org/eth"), "c1"))
    assert out.outcome == "non_english"
    assert store.query("SELECT COUNT(*) n FROM other_language_documents")[0]["n"] == 1
    assert not store.query("SELECT 1 FROM documents WHERE url='https://fr.example.org/eth'")


def test_back_off_uses_retry_after_and_doubles():
    import time
    from crawler.worker import DomainScheduler, _retry_after_s
    s = DomainScheduler(2.0)
    assert s.back_off("a.com") == 60 and s.back_off("a.com") == 120
    s.ok("a.com")
    assert s.back_off("a.com") == 60
    assert s.back_off("b.com", "30") == 30 and "b.com" in s.blocked_domains()
    assert s.back_off("c.com", "999999") == DomainScheduler.BACKOFF_MAX_S
    assert _retry_after_s("nonsense") is None and _retry_after_s("") is None
    when = time.strftime("%a, %d %b %Y %H:%M:%S GMT", time.gmtime(time.time() + 300))
    assert 250 < _retry_after_s(when) <= 301


def test_tracker_hosts_match_subdomains_only():
    from crawler.fetcher import is_tracker
    assert is_tracker("https://www.googletagmanager.com/gtm.js?id=1")
    assert is_tracker("https://widget.intercom.io/widget/x") and is_tracker("https://cdn.cookielaw.org/a.js")
    assert not is_tracker("https://docs.uniswap.org/") and not is_tracker("https://notgoogle-analytics.com.evil/")
    assert not is_tracker("https://segment.com.example.org/")


def test_reclean_day_applies_rules_and_refuses_posted_days(tmp_path):
    import json
    import time
    from crawler.reclean import reclean_day
    store, pipe = _pipe(tmp_path)
    day = time.strftime("%Y-%m-%d", time.gmtime())
    t = time.time()
    crypto = "Staking on Ethereum lets validators earn ETH rewards while securing the chain and the rollups on it. "
    rows = [("https://a.example.org/1", crypto * 20), ("https://a.example.org/2", crypto * 2 + "0xdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef 12345 " * 200),
            ("https://a.example.org/3", "La blockchain est une technologie pour les validateurs et le staking de ETH. " * 20)]
    for i, (u, text) in enumerate(rows):
        store.execute("INSERT INTO documents(url, domain, title, kind, text, words, est_tokens, relevance, judge, sha256, "
                      "crawler_id, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                      (u, "a.example.org", "t", "html", text, len(text.split()), len(text) // 4, 0.9, "lexicon",
                       f"h{i}", "c1", t))
    res = reclean_day(store, pipe, pipe.s, day, apply=True, data_dir=tmp_path)
    assert res["summary"]["junk"] == 1 and res["summary"]["non_english"] == 1 and res["summary"]["kept"] == 1
    assert [r["url"] for r in store.query("SELECT url FROM documents")] == ["https://a.example.org/1"]
    assert store.query("SELECT reason FROM rejected_documents")[0]["reason"].startswith("mostly hex")
    assert json.loads((tmp_path / "rejected" / f"{day}-quality.json").read_text())["summary"]["pages"] == 3

    (tmp_path / "rewards").mkdir(exist_ok=True)
    (tmp_path / "rewards" / f"{int(t) // 86400}.json").write_text("{}")
    import pytest
    with pytest.raises(SystemExit):
        reclean_day(store, pipe, pipe.s, day, apply=True, data_dir=tmp_path)


def test_sites_take_turns_instead_of_queueing_on_one_site(tmp_path):
    import asyncio
    from crawler.store import Store
    from crawler.worker import DomainScheduler
    st = Store(tmp_path / "crawl.sqlite")
    for i in range(5):  # the big site's links were found first
        st.enqueue(f"https://big.com/p{i}", "big.com", 1, 0.9, None)
    st.enqueue("https://b.org/x", "b.org", 1, 0.9, None)
    st.enqueue("https://c.net/y", "c.net", 1, 0.9, None)
    st.enqueue("https://low.io/z", "low.io", 1, 0.5, None)
    s = DomainScheduler(0.0, st)

    async def take(n):
        got = []
        for _ in range(n):
            row = await s.lease(st, "cid")
            got.append(row["domain"])
            s.busy.discard(row["domain"])
        return got

    first = asyncio.run(take(3))
    assert sorted(first) == ["b.org", "big.com", "c.net"]      # three sites, not three pages of one
    rest = asyncio.run(take(5))
    assert rest[:4] == ["big.com"] * 4 and rest[4] == "low.io"  # lower priority only when the rest is done


def test_lasting_delay_after_too_many_requests_and_recovery(tmp_path):
    from crawler.config import Settings
    from crawler.store import Store
    from crawler.worker import DomainScheduler
    st = Store(tmp_path / "crawl.sqlite")
    s = DomainScheduler(2.0, st, Settings(max_domain_delay_s=10, slow_sites={"slow.com": 15}))
    assert s.min_delay("a.com") == 2
    s.back_off("a.com")
    assert s.min_delay("a.com") == 4
    s.ok("a.com")                       # one good page ends the pause but not the longer wait
    assert s.min_delay("a.com") == 4
    s.back_off("a.com"); s.back_off("a.com")
    assert s.min_delay("a.com") == 10   # capped
    assert DomainScheduler(2.0, st).min_delay("a.com") == 10   # kept across restarts
    for _ in range(DomainScheduler.RECOVER_AFTER):
        s.ok("a.com")
    assert s.min_delay("a.com") == 5
    for _ in range(DomainScheduler.RECOVER_AFTER):
        s.ok("a.com")
    assert s.min_delay("a.com") == 2.5
    for _ in range(DomainScheduler.RECOVER_AFTER):
        s.ok("a.com")
    assert s.min_delay("a.com") == 2 and st.site("a.com")["delay_s"] is None
    assert s.min_delay("slow.com") == 15 and s.min_delay("www.slow.com") == 15 and s.min_delay("notslow.com") == 2


def test_site_limits_follow_what_the_site_gave(tmp_path):
    import asyncio
    from crawler.config import Settings
    from crawler.store import Store
    from crawler.worker import DomainScheduler, site_limit
    cfg = Settings(max_pages_per_domain=500, high_max_per_domain=20000, low_max_per_domain=200)
    row = lambda p, k, r=0: {"pages": p, "kept": k, "refused": r}
    assert site_limit(None, cfg) == 500
    assert site_limit(row(40, 40), cfg) == 500          # too early to tell
    assert site_limit(row(100, 45), cfg) == 20000       # mostly kept
    assert site_limit(row(1200, 400), cfg) == 20000     # already past 500 and still a third kept
    assert site_limit(row(300, 60), cfg) == 500
    assert site_limit(row(150, 5), cfg) == 200          # mostly rejected
    assert site_limit(row(25, 0, 25), cfg) == 25        # refuses us: stop now
    st = Store(tmp_path / "crawl.sqlite")
    for _ in range(25):
        st.record_page("refuses.com", refused=True)
    st.enqueue("https://refuses.com/a", "refuses.com", 1, 0.9, None)
    st.enqueue("https://fine.com/a", "fine.com", 1, 0.5, None)
    s = DomainScheduler(0.0, st, cfg)
    row = asyncio.run(s.lease(st, "cid"))
    assert row["domain"] == "fine.com" and s.over_limit("refuses.com")
    assert asyncio.run(s.lease(st, "cid")) is None


def test_sites_table_is_filled_from_history(tmp_path):
    import sqlite3
    from crawler.store import Store
    path = tmp_path / "crawl.sqlite"
    st = Store(path)
    st.enqueue("https://h.com/1", "h.com", 1, 0.9, None); st.finish("https://h.com/1", "done")
    st.enqueue("https://h.com/2", "h.com", 1, 0.9, None); st.finish("https://h.com/2", "failed")
    st.execute("DELETE FROM sites")
    st.close()
    st = Store(path)
    r = st.site("h.com")
    assert r["pages"] == 2 and r["kept"] == 0


def test_training_mix_caps_each_site_share():
    from training import prepare as P
    sizes = {"bigforum.org": 400, **{f"s{i}.com": 10 for i in range(60)}}
    b = P.site_budget(sizes, 0.03)
    mix = {k: min(v, b) for k, v in sizes.items()}
    assert max(mix.values()) / sum(mix.values()) <= 0.0301 and mix["s0.com"] == 10
    assert P.site_budget({f"s{i}.com": 10 for i in range(60)}, 0.03) is None  # nobody over the cap
    assert P.site_budget({"a.com": 50, "b.com": 50}, 0.03) is None            # too few sites for a cap
    assert P.site_budget(sizes, 0) is None

    docs = [{"domain": "bigforum.org", "text": "x" * 40, "sha256": f"{i:064x}"} for i in range(10)]
    docs += [{"domain": f"s{i}.com", "text": "y" * 10, "sha256": f"{1000 + i:064x}"} for i in range(60)]
    orig = P.iter_docs
    P.iter_docs = lambda m, b: iter(docs)
    try:
        out, rep = P.site_cap_exclusions({}, None, 0.03)
        again, _ = P.site_cap_exclusions({}, None, 0.03)
    finally:
        P.iter_docs = orig
    assert out == again and len(out) == 10 - rep["capped_sites"]["bigforum.org"]["kept_chars"] // 40
    assert all(k.startswith("0" * 60) or int(k, 16) < 10 for k in out)      # only the big site's documents


def test_refusing_site_is_tried_again_after_30_days(tmp_path):
    import time
    from crawler.store import Store
    from crawler.worker import DomainScheduler
    st = Store(tmp_path / "crawl.sqlite")
    for _ in range(20):
        st.record_page("refuses.com", refused=True)
    s = DomainScheduler(0.0, st)
    s.site_rows = st.sites()
    assert s.over_limit("refuses.com")
    since = st.site("refuses.com")["refused_since"]
    assert since and abs(since - time.time()) < 5
    st.mark_refused("refuses.com", time.time() - 29 * 86400)
    s.site_rows = st.sites()
    assert s.over_limit("refuses.com")                          # not yet
    st.mark_refused("refuses.com", time.time() - 31 * 86400)
    s.site_rows = st.sites()
    assert not s.over_limit("refuses.com")                      # tried again, counted from zero
    assert st.site("refuses.com")["pages"] == 0 and st.site("refuses.com")["refused_since"] is None
    for _ in range(20):
        st.record_page("refuses.com", refused=True)
    s.site_rows = st.sites()
    assert s.over_limit("refuses.com")                          # same rule again: stopped for another 30 days


def test_high_yield_sites_go_first_among_same_priority_but_new_sites_still_get_turns(tmp_path):
    import asyncio, time
    from crawler.store import Store
    from crawler.worker import DomainScheduler
    st = Store(tmp_path / "crawl.sqlite")
    for d, kept, tokens in (("good.com", 60, 3000), ("meh.com", 20, 500)):   # 1,800 and 100 tokens per page
        for i in range(100):
            st.record_page(d, kept=i < kept, tokens=tokens if i < kept else 0)
    for d in ("good.com", "meh.com", "new.com"):
        for i in range(10):
            st.enqueue(f"https://{d}/p{i}", d, 1, 0.9, None)
    s = DomainScheduler(0.0, st)

    async def pick():
        row = await s.lease(st, "cid")
        s.busy.discard(row["domain"])
        return row["domain"]

    async def picks(n):
        return [await pick() for _ in range(n)]

    got = asyncio.run(picks(4))
    assert got[:3] == ["good.com"] * 3 and got[3] != "good.com"   # one pick in 4 explores
    s.next_ok["good.com"] = time.time() + 2                       # still polite: a waiting site is skipped
    assert asyncio.run(pick()) == "new.com"                       # unknown (500 per page) before meh (100)


def test_sites_are_ranked_by_clean_tokens_per_page_not_by_kept_share(tmp_path):
    import asyncio
    from crawler.store import Store
    from crawler.worker import DomainScheduler
    st = Store(tmp_path / "crawl.sqlite")
    for i in range(100):
        st.record_page("stats.io", kept=i < 90, tokens=250 if i < 90 else 0)     # 90% kept, 225 tokens per page
        st.record_page("blog.org", kept=i < 40, tokens=3500 if i < 40 else 0)    # 40% kept, 1,400 tokens per page
    for d in ("stats.io", "blog.org"):
        st.enqueue(f"https://{d}/a", d, 1, 0.9, None)
    s = DomainScheduler(0.0, st)
    assert asyncio.run(s.lease(st, "cid"))["domain"] == "blog.org"
    assert s.site_yield("blog.org") == 1400 and s.site_yield("stats.io") == 200


def test_site_tokens_are_filled_from_stored_documents(tmp_path):
    import sqlite3
    from crawler.store import Store
    path = tmp_path / "crawl.sqlite"
    st = Store(path)
    st.record_page("h.com", kept=True, tokens=10)
    st.execute("INSERT INTO documents(url, domain, title, kind, text, words, est_tokens, relevance, judge, sha256, "
               "crawler_id, fetched_at) VALUES ('https://h.com/1','h.com','t','html','x',1,1234,1,'lexicon','abc','c',0)")
    st.close()
    con = sqlite3.connect(path)   # a database from before the column existed
    con.execute("ALTER TABLE sites DROP COLUMN kept_tokens")
    con.commit(); con.close()
    assert Store(path).site("h.com")["kept_tokens"] == 1234


def test_merkle_proof_leads_to_the_daily_root():
    import hashlib
    from crawler.export import merkle_root
    from crawler.web import merkle_proof
    for n in (1, 2, 3, 5, 8, 13):
        leaves = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(n)]
        root = merkle_root(leaves)
        for i in range(n):
            h = bytes.fromhex(leaves[i])
            for step in merkle_proof(leaves, i):
                s = bytes.fromhex(step["hash"])
                h = hashlib.sha256(h + s if step["side"] == "right" else s + h).digest()
            assert h.hex() == root, (n, i)


def test_verify_lookup_covers_every_state(tmp_path):
    import json, time
    from crawler import chain
    from crawler.store import Store
    from crawler.web import ReadOnlyDB, RateLimiter, VerifyLookup
    path = tmp_path / "crawl.sqlite"
    st = Store(path)
    st.upsert_registered(7, "satoshi", "0x" + "a" * 40, 0)
    cid = st.query("SELECT id FROM crawlers WHERE chain_id=7")[0]["id"]
    st.upsert_crawler("team1", "hal")
    epoch = int(time.time() // 86400) - 3
    t = epoch * 86400 + 100
    doc = "INSERT INTO documents(url, domain, title, kind, text, words, est_tokens, relevance, judge, sha256, " \
          "crawler_id, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"
    shas = [f"{i:064x}" for i in range(1, 6)]
    for i, h in enumerate(shas):
        st.execute(doc, (f"https://a.org/p{i}", "a.org", f"Page {i}", "html", "text", 1, 100 + i, 1.0, "lexicon", h,
                         cid if i != 4 else "team1", t + i))
    st.execute(doc, ("https://a.org/long#part-1", "a.org", "Long (part 1 of 2)", "html", "x", 1, 50, 1, "lexicon",
                     "f" * 64, cid, time.time()))
    st.execute(doc, ("https://a.org/long#part-2", "a.org", "Long (part 2 of 2)", "html", "x", 1, 60, 1, "lexicon",
                     "e" * 64, cid, time.time()))
    st.execute("INSERT INTO rejected_documents(url, domain, title, est_tokens, sha256, crawler_id, fetched_at, reason, "
               "rejected_at) VALUES ('https://b.org/x','b.org','Gone',10,'ab',?,?,'too short once menus are removed',?)",
               (cid, t, time.time()))
    st.log_event(cid, "https://c.org/off", "offtopic")
    st.enqueue("https://d.org/wait", "d.org", 1, 0.5, None)
    root = chain.dataset_root_for_day(st, epoch)
    rewards = tmp_path / "rewards"
    rewards.mkdir()
    (rewards / f"{epoch}.json").write_text(json.dumps({
        "epoch": epoch, "registry": "0x" + "1" * 40, "dataset_root": root, "posted_tx": "0x" + "9" * 64,
        "crawlers": [{"crawler_id": 7, "tokens": 406, "docs": 4, "pq": {
            "scheme": "ML-DSA-65", "key_hash": "0x01", "message": "0x02", "signature_sha256": "03",
            "signature": "0x04", "public_key": "0x05"}}]}))
    chain.write_day_leaves(rewards, epoch, chain.day_leaves(st, epoch), root)
    st.execute("INSERT INTO chain_activity(tx, log_index, block, time, contract, kind, data) VALUES (?,?,?,?,?,?,?)",
               ("8" * 64, 0, 1, t, "0xv", "verified", json.dumps({"epoch": epoch, "id": 7, "tokens": "406", "docs": "4"})))
    v = VerifyLookup(ReadOnlyDB(path, registry="0x" + "1" * 40, distributor="0xd"))

    k = v.lookup("https://a.org/p2?utm_source=x")          # tracking parameters are ignored, as when crawling
    assert k["status"] == "kept" and len(k["parts"]) == 1
    p = k["parts"][0]
    assert p["crawler"]["name"] == "satoshi" and p["tokens"] == 102 and p["sha256"] == shas[2]
    d = p["day"]
    assert d["state"] == "posted" and d["dataset_root"] == root and d["proof"]["index"] == 2
    assert d["signature"]["attest_tx"] == "0x" + "8" * 64 and d["signature"]["tokens"] == 406
    team = v.lookup("http://a.org/p4")["parts"][0]             # http/https variants are found too
    assert team["crawler"]["team"] is True and "signature" not in team["day"]
    long = v.lookup("https://a.org/long")
    assert [x["tokens"] for x in long["parts"]] == [50, 60] and long["parts"][0]["day"]["state"] == "today"
    gone = v.lookup("https://b.org/x")
    assert gone["status"] == "removed" and "too short" in gone["parts"][0]["reason"]
    assert v.lookup("https://c.org/off")["reason"].startswith("Off-topic")
    assert v.lookup("https://d.org/wait")["status"] == "queued"
    assert v.lookup("https://e.org/")["status"] == "never"
    assert v.lookup("not a url")["status"] == "invalid"
    assert "text" not in json.dumps(k)                          # never the crawled text

    rl = RateLimiter(3, 60)
    assert [rl.check("ip", 100 + i) for i in range(3)] == [0, 0, 0]
    assert rl.check("ip", 103) > 0 and rl.check("other", 103) == 0 and rl.check("ip", 161) == 0


def test_a_dead_browser_sends_the_page_back_and_stops_the_crawler(tmp_path):
    import asyncio
    from crawler.config import Settings
    from crawler.store import Store
    from crawler.worker import Crawler, DomainScheduler

    class DeadBrowser:
        is_connected = lambda self: False

    class Ctx:
        browser = DeadBrowser()

    class F:
        ctx = Ctx()
        async def fetch(self, url):
            raise RuntimeError("Page.goto: Target page, context or browser has been closed")
        async def revive(self):
            raise RuntimeError("browser has been closed")

    st = Store(tmp_path / "crawl.sqlite")
    for i in range(50):
        st.enqueue(f"https://s{i}.org/", f"s{i}.org", 1, 0.9, None)
    sched = DomainScheduler(0.0, st)
    c = Crawler("cid", "x", st, None, F(), None, sched, Settings())
    asyncio.run(c.run(asyncio.Event()))
    assert c.health["browser_down"] and c.pages == 1                 # stopped after the first failure
    assert st.query("SELECT COUNT(*) n FROM frontier WHERE state='queued'")[0]["n"] == 50   # nothing burned
    assert st.query("SELECT COUNT(*) n FROM sites")[0]["n"] == 0                            # no site blamed


def test_a_seed_is_read_even_on_a_site_past_its_limit(tmp_path):
    import asyncio
    from crawler.store import Store
    from crawler.worker import SEED_PRIORITY, DomainScheduler
    st = Store(tmp_path / "crawl.sqlite")
    for i in range(600):
        st.record_page("big.com", kept=i < 100)          # past its 500-page limit
    st.enqueue("https://big.com/found", "big.com", 2, 0.9, None)
    st.enqueue("https://big.com/our-docs", "big.com", 0, SEED_PRIORITY, "seed")
    s = DomainScheduler(0.0, st)
    row = asyncio.run(s.lease(st, "cid"))
    assert row["url"] == "https://big.com/our-docs"
    s.busy.clear()
    assert asyncio.run(s.lease(st, "cid")) is None        # its other pages still wait


def test_a_page_counts_once_even_when_reread_after_an_edit(tmp_path):
    import asyncio
    store, pipe = _pipe(tmp_path)
    a = ("OKrawl crawlers read the crypto web on X Layer. Each crawler's daily contribution is signed with ML-DSA-65 "
         "and the dataset root is posted on chain. Validators, rollups, stablecoins and DeFi protocols are covered. ")
    b = ("This page was rewritten. Bitcoin miners, Ethereum staking, zero-knowledge rollups and smart contract "
         "audits are explained in plain words, with the token economics of crawler rewards paid in OKB. ")
    first = asyncio.run(pipe.process(_html("<p>" + a * 6 + "</p>")("https://okrawl.fun/about"), "c1"))
    again = asyncio.run(pipe.process(_html("<p>" + b * 6 + "</p>")("https://okrawl.fun/about"), "c2"))
    assert first.outcome == "kept" and first.est_tokens > 0
    assert again.outcome == "duplicate" and not again.est_tokens           # no second document, no second reward
    assert store.query("SELECT COUNT(*) n FROM documents WHERE url='https://okrawl.fun/about'")[0]["n"] == 1
    store.enqueue("https://okrawl.fun/x", "okrawl.fun", 0, 2.0, "seed"); store.finish("https://okrawl.fun/x", "done")
    assert store.enqueue("https://okrawl.fun/x", "okrawl.fun", 0, 2.0, "seed") is False   # a read URL is not queued again


def test_verify_finds_a_page_however_its_address_is_written(tmp_path):
    import time
    from crawler.store import Store
    from crawler.web import ReadOnlyDB, VerifyLookup
    path = tmp_path / "crawl.sqlite"
    st = Store(path)
    st.upsert_crawler("t1", "hal")
    doc = "INSERT INTO documents(url, domain, title, kind, text, words, est_tokens, relevance, judge, sha256, " \
          "crawler_id, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"
    now = time.time()
    st.execute(doc, ("https://docs.example.org/guide/", "docs.example.org", "Guide", "html", "t", 1, 10, 1, "lexicon",
                     "a" * 64, "t1", now))
    # read at /old-start/, stored under the address it redirected to
    st.log_event("t1", "https://site.io/old-start/", "kept")
    st.execute(doc, ("https://site.io/start/", "site.io", "Start", "html", "t", 1, 20, 1, "lexicon", "b" * 64, "t1",
                     time.time()))
    v = VerifyLookup(ReadOnlyDB(path))
    for asked in ("https://docs.example.org/guide/", "http://docs.example.org/guide", "https://www.docs.example.org/guide/",
                  "https://docs.example.org/en/guide/", "docs.example.org/guide"):
        got = v.lookup(asked)
        assert got["status"] == "kept" and got["url"] == "https://docs.example.org/guide/", asked
    r = v.lookup("https://site.io/old-start/")
    assert r["status"] == "kept" and r["parts"][0]["title"] == "Start" and r["redirected_from"] == "https://site.io/old-start/"


def test_listing_pages_are_not_kept_and_old_ones_can_be_taken_out(tmp_path):
    import asyncio, json
    from crawler.unlist import unlist
    store, pipe = _pipe(tmp_path)
    text = ("Ethereum validators stake ETH and attest to blocks; rollups post transaction data to layer 1, and DeFi "
            "protocols such as decentralized exchanges and lending markets settle on chain with smart contracts. ") * 6
    tag = asyncio.run(pipe.process(_html("<p>" + text + "</p>")("https://news.example.io/tag/defi/"), "c1"))
    art = asyncio.run(pipe.process(_html("<p>" + text.replace("Ethereum", "Bitcoin") + "</p>")(
        "https://news.example.io/2026/12/defi-explained/"), "c1"))
    assert tag.outcome == "listing" and tag.extracted is not None and art.outcome == "kept"
    # a listing page kept before the rule existed
    store.execute("INSERT INTO documents(url, domain, title, kind, text, words, est_tokens, relevance, judge, sha256, "
                  "crawler_id, fetched_at) VALUES ('https://blog.example.io/author/alice/','blog.example.io',"
                  "'Alice, Author at Example','html','x',1,50,1,'lexicon','ab12',"
                  "'c1', 1798700000)")
    dry = unlist(store, False, tmp_path)
    assert dry["pages"] == 1 and dry["tokens"] == 50
    assert store.query("SELECT COUNT(*) n FROM documents")[0]["n"] == 2        # report only
    done = unlist(store, True, tmp_path)
    assert done["pages"] == 1 and store.query("SELECT COUNT(*) n FROM documents")[0]["n"] == 1
    gone = store.query("SELECT reason FROM rejected_documents WHERE url='https://blog.example.io/author/alice/'")
    assert gone and gone[0]["reason"].startswith("a list of links")
    record = json.loads(open(done["record"]).read())
    assert record["pages"][0]["url"] == "https://blog.example.io/author/alice/" and "text" not in record["pages"][0]
    # interrupted after the copy but before the delete: a second run finishes without copying it twice
    store.execute("INSERT INTO documents(id, url, domain, title, kind, text, words, est_tokens, relevance, judge, "
                  "sha256, crawler_id, fetched_at) SELECT id, url, domain, title, kind, text, words, est_tokens, "
                  "relevance, judge, sha256, crawler_id, fetched_at FROM rejected_documents")
    again = unlist(store, True, tmp_path)
    assert again["pages"] == 1 and store.query("SELECT COUNT(*) n FROM documents")[0]["n"] == 1
    assert store.query("SELECT COUNT(*) n FROM rejected_documents")[0]["n"] == 1
