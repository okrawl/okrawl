"""Live site server: opens the crawlers' database READ-ONLY and serves a JSON API and a live stream (SSE).

    python -m crawler serve --port 8080

Runs on the same machine as the crawlers, on the same data folder. It never writes to the database, so it can face
the public internet (put a reverse proxy with HTTPS in front of it).
"""
from __future__ import annotations

import json
import mimetypes
import sqlite3
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

mimetypes.add_type("text/javascript", ".mjs")
mimetypes.add_type("application/wasm", ".wasm")

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# The model ladder: training tokens needed per model (same as the README).
MODEL_LADDER = [
    # "hf": the Hugging Face repo, once the model is trained and published
    # "trained_tokens": how many tokens a released model was trained for (it can see its data more than once)
    {"name": "OKrawl-1", "params": "42M", "tokens_needed": 100_000_000, "hf": "okrawl/OKrawl-1",
     "trained_tokens": 100_000_000},
    {"name": "OKrawl-1.1", "params": "42M", "tokens_needed": 200_000_000, "hf": "okrawl/OKrawl-1.1",
     "trained_tokens": 300_000_000},
    {"name": "OKrawl-2", "params": "125M", "tokens_needed": 1_000_000_000},
    {"name": "OKrawl-3", "params": "350M", "tokens_needed": 4_000_000_000},
    {"name": "OKrawl-4", "params": "1B", "tokens_needed": 10_000_000_000},
]

PUBLIC_OUTCOMES = ("kept", "offtopic", "listing", "duplicate", "near_duplicate", "thin", "junk", "repetitive", "non_english",
                   "error", "robots")


def _short_owner(addr: str | None) -> str | None:
    if not addr:
        return None
    return addr if len(addr) < 12 else f"{addr[:6]}…{addr[-4:]}"


class ReadOnlyDB:
    """A separate read-only connection per thread. WAL lets it read while the crawlers write."""

    def __init__(self, path: Path, hidden: tuple[str, ...] = (), registry: str | None = None,
                 distributor: str | None = None):
        self.path = path
        self.distributor = distributor
        # daily reward files (written by `crawler chain daily`); only this registry's network counts
        self.rewards_dir = path.parent / "rewards"
        self.registry = registry
        # crawler ids left off the public site (e.g. a testnet rehearsal crawler); their data still counts in totals
        self.hidden = tuple(hidden)
        self._local = threading.local()

    def _not_hidden(self, col: str) -> tuple[str, tuple]:
        if not self.hidden:
            return "", ()
        return f" AND {col} NOT IN ({','.join('?' * len(self.hidden))})", self.hidden

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "c", None)
        if c is None:
            c = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
            c.row_factory = sqlite3.Row
            self._local.c = c
        return c

    def q(self, sql: str, params=()) -> list[sqlite3.Row]:
        return self.conn().execute(sql, params).fetchall()

    # ---- API data ----
    def pool_events(self) -> dict:
        """Latest Deposited and EpochPosted events of this network's RewardDistributor (from `chain sync`)."""
        if not self.distributor:
            return {}
        try:
            r = self.q("SELECT value FROM meta WHERE key=?", (f"pool:{self.distributor.lower()}",))
        except sqlite3.OperationalError:
            return {}
        out = json.loads(r[0]["value"]) if r else {}
        c = self.q("SELECT value FROM meta WHERE key=?", (f"pool-sync:{self.distributor.lower()}",))
        out["synced_block"] = int(c[0]["value"]) - 1 if c else None  # last block scanned
        return out

    def estimate(self, now: float) -> dict | None:
        """Today's (UTC) rewards so far, if the day ended now: the pool the nightly run would pay (what is waiting in
        RewardDistributor, capped by the daily limit, as last read by `chain sync`), split by the clean tokens each
        registered crawler has added today. Same selection and formula as `chain.compute_rewards`.

        None when the pool reading is missing or older than 30 minutes, and in the first 30 minutes of a UTC day,
        while the nightly run is still paying the day before out of the same pool."""
        bal = self.pool_events().get("balance")
        if not bal or now - bal.get("time", 0) > 1800 or now % 86400 < 1800:
            return None
        pool = min(int(bal["available"]), int(bal["cap"]))
        day0 = now // 86400 * 86400
        rows = self.q(
            "SELECT c.id, COALESCE(SUM(d.est_tokens),0) AS tokens FROM crawlers c JOIN documents d "
            "ON d.crawler_id=c.id AND d.fetched_at >= ? AND d.fetched_at < ? "
            "WHERE c.chain_id IS NOT NULL AND c.owner IS NOT NULL GROUP BY c.id", (day0, day0 + 86400))
        total = sum(r["tokens"] for r in rows)
        per = {r["id"]: {"tokens": r["tokens"], "reward": str(pool * r["tokens"] // total if total else 0)}
               for r in rows}
        return {"day": time.strftime("%Y-%m-%d", time.gmtime(day0)), "pool": str(pool), "available": bal["available"],
                "cap": bal["cap"], "as_of": bal["time"], "tokens": total, "per": per}

    def claims(self) -> dict:
        """Claimed events of this network's RewardDistributor (from `chain sync`): {"<epoch>:<owner>": {tx, ...}}."""
        if not self.distributor:
            return {}
        try:
            r = self.q("SELECT value FROM meta WHERE key=?", (f"claims:{self.distributor.lower()}",))
        except sqlite3.OperationalError:
            return {}
        return json.loads(r[0]["value"]) if r else {}

    _activity_cache: tuple[float, dict] | None = None

    def activity(self, limit: int = 40) -> dict:
        """Everything OKrawl's contracts did, from `chain sync` (chain_activity): running totals and the latest events,
        newest first, with crawler names filled in. A day's signature checks are grouped into one item. Cached 30 s."""
        now = time.time()
        if self._activity_cache and now - self._activity_cache[0] < 30:
            return self._activity_cache[1]
        try:
            rows = self.q("SELECT tx, block, time, kind, data FROM chain_activity ORDER BY block, log_index")
        except sqlite3.OperationalError:  # not synced yet
            rows = []
        hidden = set(self.hidden)
        crawlers = [r for r in self.q("SELECT id, name, owner, chain_id FROM crawlers WHERE chain_id IS NOT NULL")
                    if r["id"] not in hidden]
        by_chain = {r["chain_id"]: {"id": r["id"], "name": r["name"]} for r in crawlers}
        # who earned in each posted day, from the day's reward file: epoch -> owner -> crawler ids with a reward,
        # so a claim names only the crawlers that earned that day, not ones the wallet started later
        earned_in: dict[int, dict[str, list]] = {}
        for _, data in reward_files(self.rewards_dir, self.registry):
            per = earned_in.setdefault(data.get("epoch"), {})
            for c in sorted(data.get("crawlers", []), key=lambda c: c["crawler_id"]):
                if int(c.get("reward", "0")) > 0:
                    per.setdefault(str(c.get("owner", "")).lower(), []).append(c["crawler_id"])
        tot = {k: 0 for k in ("deposited", "posted", "claimed", "returned", "withdrawn", "burned")}
        tot.update(days=0, started=0, verified=0)
        items: list[dict] = []
        for r in rows:
            d, k = json.loads(r["data"]), r["kind"]
            it = {"kind": k, "tx": r["tx"], "time": r["time"], "block": r["block"]}
            day = lambda e: time.strftime("%Y-%m-%d", time.gmtime(int(e) * 86400))
            if k == "spawned":
                tot["burned"] += int(d["burned"]); tot["started"] += 1
                it |= {"crawler": by_chain.get(d["id"], {"id": None, "name": d["name"]}), "burned": d["burned"]}
            elif k == "stopped":
                it |= {"crawler": by_chain.get(d["id"])}
            elif k == "deposited":
                tot["deposited"] += int(d["amount"]); it |= {"amount": d["amount"], "from": d["from"]}
            elif k == "posted":
                tot["posted"] += int(d["total"]); tot["days"] += 1; it |= {"amount": d["total"], "day": day(d["epoch"])}
            elif k == "claimed":
                tot["claimed"] += int(d["amount"])
                ids = earned_in.get(d["epoch"], {}).get(d["account"].lower(), [])
                it |= {"amount": d["amount"], "day": day(d["epoch"]), "account": d["account"],
                       "crawlers": [by_chain[i] for i in ids if i in by_chain]}
            elif k == "closed":
                tot["returned"] += int(d["returned"]); it |= {"amount": d["returned"], "day": day(d["epoch"])}
            elif k == "withdrawn":
                tot["withdrawn"] += int(d["amount"]); it |= {"amount": d["amount"], "to": d["to"]}
            elif k == "verified":
                tot["verified"] += 1
                prev = items[-1] if items else None
                if prev and prev["kind"] == "verified" and prev["day"] == day(d["epoch"]):
                    prev["crawlers"].append(by_chain.get(d["id"])); prev["count"] += 1; prev["tx"] = r["tx"]
                    prev["time"] = r["time"]; continue
                it |= {"day": day(d["epoch"]), "crawlers": [by_chain.get(d["id"])], "count": 1}
            else:
                continue
            items.append(it)
        bal = self.pool_events().get("balance") or {}
        out = {
            "totals": {k: (str(v) if k not in ("days", "started", "verified") else v) for k, v in tot.items()}
            | {"waiting": str(tot["posted"] - tot["claimed"] - tot["returned"]),  # posted, not claimed yet
               "pool": bal.get("available"), "pool_as_of": bal.get("time")},
            "items": list(reversed(items))[:max(1, min(limit, 200))],
            "synced": bool(rows),
        }
        self._activity_cache = (now, out)
        return out

    _stats_cache: tuple[float, dict] | None = None
    _rewards_cache: tuple[float, dict] | None = None

    def rewards(self) -> dict:
        """OKB earned by each registered crawler since it started, summed over every posted day. Claiming does not
        change it: it is what a crawler earned, not what is still waiting. Cached for 60 s."""
        now = time.time()
        if self._rewards_cache and now - self._rewards_cache[0] < 60:
            return self._rewards_cache[1]
        per: dict[int, int] = {}
        days: dict[int, list] = {}
        total, posted = 0, 0
        for f in reward_files(self.rewards_dir, self.registry):
            data = f[1]
            if not data.get("posted_tx"):  # computed but never posted on chain: nobody can claim it
                continue
            posted += 1
            for c in data.get("crawlers", []):
                amt = int(c.get("reward", "0"))
                per[c["crawler_id"]] = per.get(c["crawler_id"], 0) + amt
                days.setdefault(c["crawler_id"], []).append(
                    {"day": data["day"], "epoch": data.get("epoch"), "tokens": c.get("tokens", 0), "reward": str(amt),
                     "posted_tx": _hex_tx(data["posted_tx"])})
            total += int(data.get("total", "0"))
        out = {"per": per, "days": days, "total": total, "posted_days": posted}
        self._rewards_cache = (now, out)
        return out


    def stats(self) -> dict:
        """Totals and the leaderboard. Every open page asks for it, so one answer is shared for 2 s."""
        now = time.time()
        if self._stats_cache and now - self._stats_cache[0] < 2:
            return self._stats_cache[1]
        out = self._stats(now)
        self._stats_cache = (now, out)
        return out

    def _stats(self, now: float) -> dict:
        one = lambda s, p=(): self.q(s, p)[0][0]
        rw = self.rewards()
        est = self.estimate(now)
        tokens = one("SELECT COALESCE(SUM(est_tokens),0) FROM documents")
        outcomes = {r[0]: r[1] for r in self.q("SELECT outcome, COUNT(*) FROM events GROUP BY outcome")}
        crawlers = []
        hid, hid_p = self._not_hidden("c.id")
        rows = self.q(
            "SELECT c.id, c.name, c.owner, c.status, c.current_url, c.current_since, c.created_at, c.chain_id, "
            "(SELECT COUNT(*) FROM events e WHERE e.crawler_id=c.id) AS pages, "
            "(SELECT COUNT(*) FROM documents d WHERE d.crawler_id=c.id) AS docs, "
            "(SELECT COALESCE(SUM(est_tokens),0) FROM documents d WHERE d.crawler_id=c.id) AS tokens "
            f"FROM crawlers c WHERE 1=1{hid} ORDER BY tokens DESC, pages DESC", hid_p
        )
        for r in rows:
            crawlers.append({
                "id": r["id"], "name": r["name"], "owner": _short_owner(r["owner"]), "status": r["status"],
                # the full address, public on chain anyway (CrawlerSpawned), for the explorer link
                "owner_address": r["owner"] if r["owner"] and r["chain_id"] is not None else None,
                "team": r["chain_id"] is None,  # started from the server config, never on chain: earns nothing
                # OKB (wei, as a string) earned since it started; never goes down when the owner claims
                "earned": None if r["chain_id"] is None else str(rw["per"].get(r["chain_id"], 0)),
                "chain_id": r["chain_id"],
                # estimated OKB for today so far (wei string); None for team crawlers or when no estimate
                "est_today": None if r["chain_id"] is None or est is None
                else est["per"].get(r["id"], {}).get("reward", "0"),
                "tokens_today": None if r["chain_id"] is None or est is None
                else est["per"].get(r["id"], {}).get("tokens", 0),
                "current_url": r["current_url"] if r["status"] == "running" else None,
                "pages": r["pages"], "docs": r["docs"], "tokens": r["tokens"],
                "share": round(r["tokens"] / tokens, 4) if tokens else 0.0,
            })
        models = []
        for m in MODEL_LADDER:
            models.append({**m, "progress": round(min(1.0, tokens / m["tokens_needed"]), 4)})
        return {
            "pages_read": one("SELECT COUNT(*) FROM events"),
            "docs_kept": one("SELECT COUNT(*) FROM documents"),
            "dataset_tokens": tokens,
            "domains": one("SELECT COUNT(DISTINCT domain) FROM documents"),
            "queued": one("SELECT COUNT(*) FROM frontier WHERE state='queued'"),
            "crawlers_awake": sum(1 for c in crawlers if c["status"] == "running"),
            "pages_per_min": round(one("SELECT COUNT(*) FROM events WHERE ts > ?", (now - 600,)) / 10, 1),
            "outcomes": {k: outcomes.get(k, 0) for k in PUBLIC_OUTCOMES},
            "crawlers": crawlers,
            "rewards": {"earned": str(rw["total"]), "days": rw["posted_days"]},
            "estimate": None if est is None else {k: v for k, v in est.items() if k != "per"},
            "models": models,
            "updated_at": now,
        }

    def events(self, after: int = 0, limit: int = 60) -> list[dict]:
        limit = max(1, min(limit, 200))
        cols = ("e.id, e.ts, e.crawler_id, c.name, e.url, e.outcome, e.relevance, e.est_tokens, "
                "e.title, e.excerpt, e.terms")
        hid, hid_p = self._not_hidden("e.crawler_id")
        if after:
            rows = self.q(
                f"SELECT {cols} FROM events e LEFT JOIN crawlers c ON c.id=e.crawler_id WHERE e.id > ?{hid} "
                "ORDER BY e.id LIMIT ?", (after, *hid_p, limit))
        else:  # first load: the latest N events, oldest first
            rows = self.q(
                f"SELECT * FROM (SELECT {cols} FROM events e LEFT JOIN crawlers c ON c.id=e.crawler_id WHERE 1=1{hid} "
                "ORDER BY e.id DESC LIMIT ?) ORDER BY id", (*hid_p, limit))
        return [{
            "id": r["id"], "ts": r["ts"], "crawler": r["crawler_id"], "name": r["name"] or r["crawler_id"],
            "url": r["url"], "outcome": r["outcome"],
            "relevance": None if r["relevance"] is None else round(r["relevance"], 2),
            "tokens": r["est_tokens"],
            "title": r["title"], "excerpt": r["excerpt"],
            "terms": json.loads(r["terms"]) if r["terms"] else [],
        } for r in rows]

    _graph_cache: tuple[float, dict] | None = None

    def graph(self, max_nodes: int = 300, top_nodes: int = 56) -> dict:
        """Network map: the sites with the most kept text (nodes) and the site that first led to each one (edges).
        Seed sites link to the hub. The first `top_nodes` (tier 0) make up the first view; the rest (tier 1) appear
        as a visitor zooms in. A heavy query, so it is cached for 20 s; everyone sees the same map."""
        now = time.time()
        if self._graph_cache and now - self._graph_cache[0] < 20:
            return self._graph_cache[1]
        from urllib.parse import urlparse
        pages = {r[0]: r[1] for r in self.q(
            "SELECT domain, COUNT(*) FROM frontier WHERE state IN ('done','failed','skipped') GROUP BY domain")}
        docs = {r[0]: (r[1], r[2]) for r in self.q(
            "SELECT domain, COUNT(*), COALESCE(SUM(est_tokens),0) FROM documents GROUP BY domain")}
        top = sorted(pages, key=lambda d: (-docs.get(d, (0, 0))[1], -pages[d]))[:max_nodes]
        keep = set(top)
        seeds = {r[0] for r in self.q("SELECT DISTINCT domain FROM frontier WHERE source='seed'")}
        edges, seen = [], set()
        for dom, src in self.q("SELECT domain, MIN(source) FROM frontier WHERE source IS NOT NULL AND source != 'seed' "
                               "GROUP BY domain"):
            sd = urlparse(src).netloc.lower()
            if dom in keep and sd in keep and sd != dom and (sd, dom) not in seen:
                seen.add((sd, dom)); edges.append([sd, dom])
        linked = {b for _, b in edges}
        for d in top:  # seed sites and sites with no known parent link to the hub
            if d in seeds or d not in linked:
                edges.append(["", d])
        out = {"hub": "", "nodes": [{"id": d, "pages": pages[d], "docs": docs.get(d, (0, 0))[0],
                                      "tokens": docs.get(d, (0, 0))[1], "tier": 0 if i < top_nodes else 1}
                                     for i, d in enumerate(top)],
               "edges": edges, "updated_at": now}
        self._graph_cache = (now, out)
        return out

    def owner_crawlers(self, address: str) -> list[dict]:
        """Crawlers a wallet started on chain and their contributions (for the Run a crawler page)."""
        rows = self.q(
            "SELECT c.id, c.chain_id, c.name, c.status, c.stopped_at, c.created_at, "
            "(SELECT COUNT(*) FROM events e WHERE e.crawler_id=c.id) AS pages, "
            "(SELECT COUNT(*) FROM documents d WHERE d.crawler_id=c.id) AS docs, "
            "(SELECT COALESCE(SUM(est_tokens),0) FROM documents d WHERE d.crawler_id=c.id) AS tokens "
            "FROM crawlers c WHERE c.chain_id IS NOT NULL AND lower(c.owner)=lower(?) ORDER BY c.chain_id", (address,))
        per = self.rewards()["per"]
        est = self.estimate(time.time())
        return [{"id": r["chain_id"], "page_id": r["id"], "name": r["name"],
                 "status": "stopped" if r["stopped_at"] else r["status"],
                 "pages": r["pages"], "docs": r["docs"], "tokens": r["tokens"], "since": r["created_at"],
                 "earned": str(per.get(r["chain_id"], 0)),
                 "est_today": None if est is None else est["per"].get(r["id"], {}).get("reward", "0")} for r in rows]

    def crawler(self, cid: str) -> dict | None:
        """One crawler's page: totals, how its pages turned out, the sites it read and what it kept lately."""
        s = self.stats()
        c = next((c for c in s["crawlers"] if c["id"] == cid), None)
        if c is None:
            return None
        one = lambda sql: self.q(sql, (cid,))[0]
        row = one("SELECT created_at, stopped_at FROM crawlers WHERE id=?")
        c["since"] = row["created_at"]
        c["stopped_at"] = row["stopped_at"]
        span = one("SELECT MIN(ts), MAX(ts) FROM events WHERE crawler_id=?")
        c["first_page"], c["last_page"] = span[0], span[1]
        out = {r[0]: r[1] for r in self.q("SELECT outcome, COUNT(*) FROM events WHERE crawler_id=? GROUP BY outcome",
                                          (cid,))}
        c["outcomes"] = {k: out.get(k, 0) for k in PUBLIC_OUTCOMES}
        # sites opened: the host part of every page it read
        c["sites_read"] = one(
            "SELECT COUNT(DISTINCT lower(CASE WHEN instr(h, '/') > 0 THEN substr(h, 1, instr(h, '/') - 1) ELSE h END)) "
            "FROM (SELECT substr(url, instr(url, '://') + 3) AS h FROM events WHERE crawler_id=?)")[0]
        c["sites_kept"] = one("SELECT COUNT(DISTINCT domain) FROM documents WHERE crawler_id=?")[0]
        c["top_sites"] = [{"domain": r[0], "docs": r[1], "tokens": r[2]} for r in self.q(
            "SELECT domain, COUNT(*), COALESCE(SUM(est_tokens),0) AS t FROM documents WHERE crawler_id=? "
            "GROUP BY domain ORDER BY t DESC LIMIT 12", (cid,))]
        recent = self.q(
            "SELECT url, title, est_tokens, relevance, fetched_at FROM documents WHERE crawler_id=? "
            "ORDER BY id DESC LIMIT 25", (cid,))
        c["recent_docs"] = [{"url": r["url"], "title": r["title"], "tokens": r["est_tokens"],
                             "relevance": round(r["relevance"], 2), "ts": r["fetched_at"]} for r in recent]
        c["rank"] = 1 + [x["id"] for x in s["crawlers"]].index(cid)
        c["crawlers"] = len(s["crawlers"])
        c["reward_days"] = [] if c["team"] else list(reversed(self.rewards()["days"].get(c["chain_id"], [])))[:60]
        if c["reward_days"]:  # proof of each paid day: the owner's claim transaction, or None while not claimed yet.
            # A claim is per owner and day, so one claim covers every crawler that wallet runs.
            claimed = self.claims()
            owner = (c["owner_address"] or "").lower()
            c["reward_days"] = [d | {"claim_tx": (claimed.get(f"{d['epoch']}:{owner}") or {}).get("tx")}
                                for d in c["reward_days"]]
        # on chain: its id in CrawlerRegistry, its ML-DSA-65 key hash, and the other crawlers its wallet started
        c["registry"] = self.registry
        c["key_hash"], c["key_on_chain"], c["same_owner"] = None, False, []
        if not c["team"]:
            k = self.q("SELECT key_hash, registered FROM crawler_keys WHERE crawler_id=?", (cid,))
            if k:
                c["key_hash"], c["key_on_chain"] = k[0]["key_hash"], bool(k[0]["registered"])
            hid, hid_p = self._not_hidden("id")
            c["same_owner"] = [{"id": r["id"], "name": r["name"], "chain_id": r["chain_id"], "status": r["status"]}
                               for r in self.q("SELECT id, name, chain_id, status FROM crawlers WHERE chain_id IS NOT NULL "
                                               f"AND lower(owner)=lower(?) AND id != ?{hid} ORDER BY chain_id",
                                               (c["owner_address"], cid, *hid_p))]
        return c


def _hex_tx(h: str) -> str:
    return h if h.startswith("0x") else "0x" + h


def reward_files(rewards_dir: Path, registry: str | None = None) -> list[tuple[Path, dict]]:
    """Every daily reward file, oldest first. With `registry`, only files made for that CrawlerRegistry, so files
    left over from a testnet rehearsal never show up on mainnet."""
    out = []
    for f in sorted(rewards_dir.glob("*.json")) if rewards_dir.is_dir() else []:
        try:
            data = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if registry and str(data.get("registry", "")).lower() != registry.lower():
            continue
        out.append((f, data))
    return out


def claims_for(rewards_dir: Path, address: str, registry: str | None = None) -> dict:
    """Daily shares and proofs an owner can claim from RewardDistributor."""
    import re
    if not re.fullmatch(r"0x[0-9a-fA-F]{40}", address):
        return {"error": "invalid address", "claims": []}
    out = []
    for _, data in reward_files(rewards_dir, registry):
        for acct, c in data.get("claims", {}).items():
            if acct.lower() == address.lower():
                out.append({"epoch": data["epoch"], "day": data["day"], "amount": c["amount"], "proof": c["proof"]})
    return {"address": address, "claims": out}


# ---------------------------------------------------------------- okrawl.fun/verify

def merkle_proof(leaves: list[str], index: int) -> list[dict]:
    """The path from leaf `index` to the root of export.merkle_root's tree (sha256 of left+right, an odd last node
    paired with itself): each step is the sibling hash and the side it sits on."""
    import hashlib
    level = [bytes.fromhex(h) for h in leaves]
    path, i = [], index
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        sib = i ^ 1
        path.append({"hash": level[sib].hex(), "side": "right" if sib > i else "left"})
        level = [hashlib.sha256(level[k] + level[k + 1]).digest() for k in range(0, len(level), 2)]
        i //= 2
    return path


# why a page that was read is not in the dataset, in plain words (events.outcome -> text)
NOT_KEPT = {
    "offtopic": "Off-topic: the page was not enough about crypto.",
    "thin": "Too short: not enough text once menus and footers were removed.",
    "listing": "A list of links to other pages (a tag, author or category page). Its links were followed, but the "
               "page itself is not kept.",
    "duplicate": "A copy: the same text was already in the dataset.",
    "near_duplicate": "A near copy: almost the same text was already in the dataset.",
    "non_english": "Not in English.",
    "junk": "Mostly code, numbers or addresses rather than text.",
    "repetitive": "The text mostly repeats itself.",
    "robots": "The site's robots.txt asks crawlers not to read this page, so it was not opened.",
    "error": "The page could not be loaded.",
}


def _url_variants(url: str) -> list[str]:
    """The URL as given (normalized), then the same page written differently: https/http, with or without www.,
    with or without a trailing slash and with or without a leading /en/ language folder. Most likely first."""
    from urllib.parse import urlsplit, urlunsplit
    p = urlsplit(url)
    host = p.netloc
    hosts = [host, host[4:] if host.startswith("www.") else "www." + host]
    path = p.path or "/"
    paths = [path]
    if path.startswith("/en/"):
        paths.append(path[3:])
    elif path != "/":
        paths.append("/en" + path)
    for q in list(paths):
        if not p.query and q != "/":
            paths.append(q[:-1] if q.endswith("/") else q + "/")
    out = []
    for scheme in (p.scheme, "http" if p.scheme == "https" else "https"):
        for h in hosts:
            for q in paths:
                out.append(urlunsplit((scheme, h, q, p.query, "")))
    return list(dict.fromkeys(out))


class VerifyLookup:
    """Answers "is this page in the OKrawl dataset, and can that be proven?" for okrawl.fun/verify.
    Shows title, URL, hash and counts only: never the crawled text."""

    def __init__(self, db: ReadOnlyDB):
        self.db = db
        self._leaves: dict[int, tuple[float, list[str], dict[str, int]]] = {}

    def _day_file(self, epoch: int) -> dict | None:
        p = self.db.rewards_dir / f"{epoch}.json"
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        if self.db.registry and str(data.get("registry", "")).lower() != self.db.registry.lower():
            return None
        return data

    def _day_leaves(self, epoch: int) -> tuple[list[str], dict[str, int]] | None:
        p = self.db.rewards_dir / "leaves" / f"{epoch}.json"
        try:
            mtime = p.stat().st_mtime
        except OSError:
            return None
        hit = self._leaves.get(epoch)
        if hit and hit[0] == mtime:
            return hit[1], hit[2]
        leaves = json.loads(p.read_text())["leaves"]
        self._leaves[epoch] = (mtime, leaves, {h: i for i, h in enumerate(leaves)})
        return leaves, self._leaves[epoch][2]

    def _first_paid_day(self) -> int | None:
        days = [d.get("epoch") for _, d in reward_files(self.db.rewards_dir, self.db.registry) if d.get("posted_tx")]
        return min(days) if days else None

    def _crawler(self, cid: str) -> dict:
        r = self.db.q("SELECT id, name, chain_id FROM crawlers WHERE id=?", (cid,))
        if not r or cid in self.db.hidden:
            return {"name": None, "page_id": None, "chain_id": None, "team": None}
        r = r[0]
        return {"name": r["name"], "page_id": r["id"], "chain_id": r["chain_id"], "team": r["chain_id"] is None}

    def _day(self, doc: dict, crawler: dict) -> dict:
        """Which day the page counted for, and the proofs for that day when its root is on X Layer."""
        epoch = int(doc["fetched_at"] // 86400)
        day = {"epoch": epoch, "date": time.strftime("%Y-%m-%d", time.gmtime(epoch * 86400))}
        today = int(time.time() // 86400)
        data = self._day_file(epoch)
        if epoch >= today:
            return day | {"state": "today"}
        if not data or not data.get("posted_tx"):
            first = self._first_paid_day()
            return day | {"state": "before_rewards" if first is None or epoch < first else "not_posted"}
        day |= {"state": "posted", "dataset_root": data["dataset_root"], "posted_tx": _hex_tx(data["posted_tx"]),
                "distributor": self.db.distributor}
        got = self._day_leaves(epoch)
        if got is None:
            day["proof"] = None
        else:
            leaves, index = got
            i = index.get(doc["sha256"])
            day["proof"] = None if i is None else {"leaf": doc["sha256"], "index": i, "leaves": len(leaves),
                                                   "path": merkle_proof(leaves, i)}
        if crawler.get("chain_id") is not None:
            entry = next((c for c in data.get("crawlers", []) if c.get("crawler_id") == crawler["chain_id"]), None)
            if entry:
                tx = None
                for r in self.db.q("SELECT tx, data FROM chain_activity WHERE kind='verified'"):
                    d = json.loads(r["data"])
                    if int(d.get("epoch", -1)) == epoch and int(d.get("id", -1)) == crawler["chain_id"]:
                        tx = _hex_tx(r["tx"])
                day["signature"] = {"crawler_id": entry["crawler_id"], "tokens": entry["tokens"], "docs": entry["docs"],
                                    **{k: entry["pq"][k] for k in ("scheme", "key_hash", "message", "signature_sha256",
                                                                    "signature", "public_key")},
                                    "attest_tx": tx}
        return day

    def _redirected(self, cands: list[str]) -> str | None:
        """A page read at one address but stored under the address it redirected to (e.g. /en/docs -> /docs): the
        kept event of the address read, then the document its crawler stored at that moment."""
        for u in cands:
            ev = self.db.q("SELECT crawler_id, ts FROM events WHERE url=? AND outcome='kept' ORDER BY id DESC LIMIT 1", (u,))
            if not ev:
                continue
            d = self.db.q("SELECT url FROM documents WHERE crawler_id=? AND fetched_at BETWEEN ? AND ? "
                          "ORDER BY abs(fetched_at - ?) LIMIT 1", (ev[0]["crawler_id"], ev[0]["ts"] - 120,
                                                                   ev[0]["ts"] + 5, ev[0]["ts"]))
            if d:
                return d[0]["url"].split("#part-")[0]
        return None

    def lookup(self, raw: str) -> dict:
        from .urls import normalize
        raw = (raw or "").strip()[:2000]
        if raw and "://" not in raw:
            raw = "https://" + raw   # "ethereum.org/..." is how people often paste an address
        url = normalize(raw)
        if not url or "." not in url.split("/")[2]:
            return {"status": "invalid", "message": "That does not look like a web address, for example https://ethereum.org/roadmap/verkle-trees/"}
        cands = _url_variants(url)
        found = self._stored(cands)
        if found is None:
            moved = self._redirected(cands)
            if moved:
                found = self._stored([moved])
                if found:
                    found["redirected_from"] = url
        if found is not None:
            return found
        return self._not_stored(url, cands)

    def _stored(self, cands: list[str]) -> dict | None:
        cols = "id, url, domain, title, est_tokens, sha256, crawler_id, fetched_at"
        for table, status in (("documents", "kept"), ("rejected_documents", "removed")):
            for u in cands:
                extra = ", reason, rejected_at" if status == "removed" else ""
                rows = self.db.q(f"SELECT {cols}{extra} FROM {table} WHERE url=? OR (url >= ? AND url < ?) ORDER BY id",
                                 (u, u + "#part-", u + "#part."))
                if rows:
                    parts = []
                    for r in rows:
                        d = dict(r)
                        crawler = self._crawler(d["crawler_id"])
                        parts.append({"url": d["url"], "title": d["title"], "tokens": d["est_tokens"],
                                      "sha256": d["sha256"], "read_at": d["fetched_at"], "crawler": crawler,
                                      "day": self._day(d, crawler),
                                      **({"reason": d["reason"], "removed_at": d["rejected_at"]}
                                         if status == "removed" else {})})
                    return {"status": status, "url": u, "parts": parts}
        return None

    def _not_stored(self, url: str, cands: list[str]) -> dict:
        for u in cands:
            r = self.db.q("SELECT url, fetched_at FROM other_language_documents WHERE url=?", (u,))
            if r:
                return {"status": "rejected", "url": u, "reason": NOT_KEPT["non_english"], "read_at": r[0]["fetched_at"]}
        for u in cands:
            r = self.db.q("SELECT outcome, detail, ts FROM events WHERE url=? ORDER BY id DESC LIMIT 1", (u,))
            if r and r[0]["outcome"] != "kept":
                o = r[0]["outcome"]
                reason = NOT_KEPT.get(o, "Not kept.")
                if o == "error" and r[0]["detail"]:
                    reason += f" ({r[0]['detail'][:80]})"
                return {"status": "rejected", "url": u, "reason": reason, "read_at": r[0]["ts"]}
        for u in cands:
            r = self.db.q("SELECT state FROM frontier WHERE url=?", (u,))
            if r and r[0]["state"] in ("queued", "leased"):
                return {"status": "queued", "url": u}
            if r and r[0]["state"] in ("skipped", "failed"):
                return {"status": "rejected", "url": u, "reason": "Skipped: the page could not be read or a crawl "
                        "rule excludes it (for example robots.txt or a file type we do not read)."}
        return {"status": "never", "url": url}


class RateLimiter:
    """At most `limit` requests per `window_s` seconds from one address (sliding window)."""

    def __init__(self, limit: int = 30, window_s: float = 60.0):
        self.limit, self.window = limit, window_s
        self.hits: dict[str, list[float]] = {}
        self.lock = threading.Lock()

    def check(self, key: str, now: float | None = None) -> float:
        """0 when allowed; otherwise the seconds to wait."""
        now = time.time() if now is None else now
        with self.lock:
            h = [t for t in self.hits.get(key, []) if t > now - self.window]
            if len(h) >= self.limit:
                self.hits[key] = h
                return max(1.0, h[0] + self.window - now)
            h.append(now)
            self.hits[key] = h
            if len(self.hits) > 50_000:   # forget quiet addresses now and then
                self.hits = {k: v for k, v in self.hits.items() if v and v[-1] > now - self.window}
            return 0.0


def make_handler(db: ReadOnlyDB, web_dir: Path, allow_origins: tuple[str, ...] = ()):
    web_root = web_dir.resolve()
    rewards_dir = db.path.parent / "rewards"
    allowed = {o.rstrip("/") for o in allow_origins}
    verifier = VerifyLookup(db)
    verify_limit = RateLimiter(30, 60.0)

    class Handler(BaseHTTPRequestHandler):
        server_version = "OKrawl/0.1"

        def log_message(self, *a):  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _cors(self):
            """When the site is on another domain (e.g. a site hosted elsewhere calling this API), allow only that origin."""
            origin = self.headers.get("Origin")
            if origin and origin.rstrip("/") in allowed:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8",
                       {"Cache-Control": "no-store"})

        def do_GET(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            try:
                if u.path == "/api/stats":
                    return self._json(db.stats())
                if u.path == "/api/activity":
                    return self._json(db.activity())
                if u.path == "/api/pool":
                    return self._json({"distributor": db.distributor, **db.pool_events()})
                if u.path == "/api/events":
                    after = int(qs.get("after", ["0"])[0] or 0)
                    limit = int(qs.get("limit", ["60"])[0] or 60)
                    return self._json(db.events(after, limit))
                if u.path == "/api/graph":
                    return self._json(db.graph())
                if u.path.startswith("/api/owner/"):
                    import re as _re
                    addr = u.path.rsplit("/", 1)[-1]
                    if not _re.fullmatch(r"0x[0-9a-fA-F]{40}", addr):
                        return self._json({"error": "invalid address"}, 400)
                    return self._json({"address": addr, "crawlers": db.owner_crawlers(addr)})
                if u.path.startswith("/api/claims/"):
                    return self._json(claims_for(rewards_dir, u.path.rsplit("/", 1)[-1], db.registry))
                if u.path.startswith("/api/crawlers/"):
                    c = db.crawler(u.path.rsplit("/", 1)[-1])
                    return self._json(c) if c else self._json({"error": "not found"}, 404)
                if u.path == "/api/verify":
                    # behind Caddy the visitor's address is the first X-Forwarded-For entry
                    ip = (self.headers.get("X-Forwarded-For") or self.client_address[0]).split(",")[0].strip()
                    wait = verify_limit.check(ip)
                    if wait:
                        return self._send(429, json.dumps({"error": "too many lookups", "retry_after": int(wait) + 1}).encode(),
                                          "application/json; charset=utf-8", {"Retry-After": str(int(wait) + 1)})
                    return self._json(verifier.lookup(qs.get("url", [""])[0]))
                if u.path == "/api/stream":
                    # continue from `after` when given (0 included); otherwise send only new events
                    return self._stream(int(qs["after"][0] or 0) if "after" in qs else None)
                if u.path.startswith("/api/"):
                    return self._json({"error": "not found"}, 404)
                return self._static(u.path)
            except (sqlite3.OperationalError, ValueError) as e:
                return self._json({"error": "unavailable"}, 503)

        def _static(self, path: str):
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            target = (web_root / rel).resolve()
            if web_root not in target.parents and target != web_root / "index.html":
                return self._send(404, b"not found", "text/plain")
            if not target.is_file() and not target.suffix and target.with_suffix(".html").is_file():
                target = target.with_suffix(".html")  # /ask -> ask.html, as Caddy's try_files does
            if not target.is_file():
                return self._send(404, b"not found", "text/plain")
            ctype = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript", "image/svg+xml"):
                ctype += "; charset=utf-8"
            cache = "no-cache" if target.suffix == ".html" else "public, max-age=86400"
            self._send(200, target.read_bytes(), ctype, {"Cache-Control": cache})

        def _stream(self, after: int | None):
            """Server-Sent Events: pushes new events at once and stats every 5 s."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")  # stop nginx from buffering
            self._cors()
            self.end_headers()
            last = after if after is not None else db.q("SELECT COALESCE(MAX(id),0) FROM events")[0][0]
            last_stats = time.time()  # first stats after 5 s; the page already loaded /api/stats
            try:
                while True:
                    evs = db.events(last, 100)
                    for e in evs:
                        self.wfile.write(f"event: page\ndata: {json.dumps(e, ensure_ascii=False)}\n\n".encode())
                        last = e["id"]
                    if time.time() - last_stats > 5:
                        self.wfile.write(f"event: stats\ndata: {json.dumps(db.stats(), ensure_ascii=False)}\n\n".encode())
                        last_stats = time.time()
                    self.wfile.flush()
                    time.sleep(1.0)
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def serve(db_path: Path, host: str = "127.0.0.1", port: int = 8080, web_dir: Path = WEB_DIR,
          allow_origins: tuple[str, ...] = (), hidden_crawlers: tuple[str, ...] = (),
          registry: str | None = None, distributor: str | None = None) -> ThreadingHTTPServer:
    db = ReadOnlyDB(db_path, hidden_crawlers, registry, distributor)
    srv = ThreadingHTTPServer((host, port), make_handler(db, web_dir, allow_origins))
    srv.daemon_threads = True
    return srv
