"""SQLite-backed store: URL queue, documents, events, crawlers."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Iterable

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS crawlers (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    owner       TEXT,              -- owner's X Layer wallet address (0x...)
    pq_pubkey   TEXT,              -- reserved: ML-DSA-65 public key
    created_at  REAL NOT NULL,
    status      TEXT NOT NULL DEFAULT 'idle'
);

CREATE TABLE IF NOT EXISTS frontier (
    url         TEXT PRIMARY KEY,
    domain      TEXT NOT NULL,
    depth       INTEGER NOT NULL,
    priority    REAL NOT NULL,
    source      TEXT,
    state       TEXT NOT NULL DEFAULT 'queued',   -- queued | leased | done | failed | skipped
    leased_by   TEXT,
    leased_at   REAL,
    added_at    REAL NOT NULL,
    attempts    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS ix_frontier_pick ON frontier(state, priority DESC, added_at);
CREATE INDEX IF NOT EXISTS ix_frontier_domain ON frontier(domain, state);

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    url         TEXT UNIQUE NOT NULL,
    domain      TEXT NOT NULL,
    title       TEXT,
    kind        TEXT NOT NULL,          -- html | pdf
    text        TEXT NOT NULL,
    words       INTEGER NOT NULL,
    est_tokens  INTEGER NOT NULL,
    relevance   REAL NOT NULL,
    judge       TEXT NOT NULL,          -- lexicon | llm
    sha256      TEXT NOT NULL,
    minhash     BLOB,
    crawler_id  TEXT NOT NULL,
    fetched_at  REAL NOT NULL,
    shard       TEXT                    -- set on export
);
CREATE UNIQUE INDEX IF NOT EXISTS ix_docs_sha ON documents(sha256);
CREATE INDEX IF NOT EXISTS ix_docs_crawler ON documents(crawler_id);
-- small covering index: per-crawler and per-site totals without reading the (large) text rows
CREATE INDEX IF NOT EXISTS ix_docs_totals ON documents(crawler_id, domain, est_tokens);
CREATE INDEX IF NOT EXISTS ix_docs_shard ON documents(shard);

-- pages taken out of the dataset after they were kept (by hand or by a rule applied to a day's earlier pages)
CREATE TABLE IF NOT EXISTS rejected_documents (
    id INT, url TEXT, domain TEXT, title TEXT, kind TEXT, text TEXT, words INT, est_tokens INT, relevance REAL,
    judge TEXT, sha256 TEXT, minhash, crawler_id TEXT, fetched_at REAL, shard TEXT, reason TEXT, rejected_at REAL
);

-- crypto pages in other languages: kept apart from the English training set and not counted for rewards
CREATE TABLE IF NOT EXISTS other_language_documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    url         TEXT UNIQUE NOT NULL,
    domain      TEXT NOT NULL,
    title       TEXT,
    kind        TEXT NOT NULL,
    text        TEXT NOT NULL,
    words       INTEGER NOT NULL,
    est_tokens  INTEGER NOT NULL,
    relevance   REAL NOT NULL,
    sha256      TEXT UNIQUE NOT NULL,
    crawler_id  TEXT NOT NULL,
    fetched_at  REAL NOT NULL
);

-- on how many stored pages of a site each short line appeared (menus, footers): see quality.strip_boilerplate
CREATE TABLE IF NOT EXISTS site_lines (
    domain      TEXT NOT NULL,
    k           INTEGER NOT NULL,
    pages       INTEGER NOT NULL,
    PRIMARY KEY (domain, k)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS lsh_buckets (
    band        INTEGER NOT NULL,
    bucket      TEXT NOT NULL,
    doc_id      INTEGER NOT NULL,
    PRIMARY KEY (band, bucket, doc_id)
);

CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    crawler_id  TEXT NOT NULL,
    url         TEXT NOT NULL,
    outcome     TEXT NOT NULL,          -- kept | offtopic | duplicate | near_duplicate | thin | error | robots
    relevance   REAL,
    est_tokens  INTEGER,
    detail      TEXT
);
CREATE INDEX IF NOT EXISTS ix_events_ts ON events(ts);
CREATE INDEX IF NOT EXISTS ix_events_crawler ON events(crawler_id, outcome);

-- every event of OKrawl's own contracts, for the public activity list (from `chain sync`)
CREATE TABLE IF NOT EXISTS chain_activity (
    tx          TEXT NOT NULL,
    log_index   INTEGER NOT NULL,
    block       INTEGER NOT NULL,
    time        REAL NOT NULL,
    contract    TEXT NOT NULL,          -- address, lower case
    kind        TEXT NOT NULL,          -- spawned | stopped | deposited | posted | claimed | closed | withdrawn | verified
    data        TEXT NOT NULL,          -- decoded values, JSON
    PRIMARY KEY (tx, log_index)
);
CREATE INDEX IF NOT EXISTS ix_activity_block ON chain_activity(block, log_index);
"""


class Store:
    """A single SQLite file, shared by asyncio tasks under a lock."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._conn.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        """Add new columns to older databases."""
        cols = {r["name"] for r in self._conn.execute("PRAGMA table_info(crawlers)")}
        if "current_url" not in cols:
            self._conn.execute("ALTER TABLE crawlers ADD COLUMN current_url TEXT")
        if "current_since" not in cols:
            self._conn.execute("ALTER TABLE crawlers ADD COLUMN current_since REAL")
        if "chain_id" not in cols:  # crawler id in CrawlerRegistry; NULL for team crawlers
            self._conn.execute("ALTER TABLE crawlers ADD COLUMN chain_id INTEGER")
        ecols = {r["name"] for r in self._conn.execute("PRAGMA table_info(events)")}
        for col in ("title", "excerpt", "terms"):
            if col not in ecols:
                self._conn.execute(f"ALTER TABLE events ADD COLUMN {col} TEXT")
        if "stopped_at" not in cols:  # set when the owner stopped the crawler on chain
            self._conn.execute("ALTER TABLE crawlers ADD COLUMN stopped_at REAL")
        self._conn.executescript("""
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS crawler_keys (
                crawler_id TEXT PRIMARY KEY,
                pk BLOB NOT NULL,          -- ML-DSA-65 public key (1952 bytes)
                sk BLOB NOT NULL,          -- secret key: never exposed by the API
                key_hash TEXT NOT NULL,    -- keccak256(pk), written on chain
                registered INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
        """)

    # ---- low level ----
    def execute(self, sql: str, params: Iterable = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, tuple(params))

    def query(self, sql: str, params: Iterable = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ---- crawlers ----
    def upsert_crawler(self, cid: str, name: str, owner: str | None = None) -> None:
        self.execute(
            "INSERT INTO crawlers(id, name, owner, created_at) VALUES (?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET name=excluded.name, owner=COALESCE(excluded.owner, crawlers.owner)",
            (cid, name, owner, time.time()),
        )

    def set_crawler_status(self, cid: str, status: str) -> None:
        if status == "idle":
            self.execute("UPDATE crawlers SET status=?, current_url=NULL, current_since=NULL WHERE id=?", (status, cid))
        else:
            self.execute("UPDATE crawlers SET status=? WHERE id=?", (status, cid))

    def set_crawler_current(self, cid: str, url: str | None) -> None:
        """For the live site: which page the crawler is on right now."""
        self.execute("UPDATE crawlers SET current_url=?, current_since=? WHERE id=?",
                     (url, time.time() if url else None, cid))

    def registered_crawlers(self, include_stopped: bool = False) -> list[sqlite3.Row]:
        """Crawlers started on chain. By default only running ones (stopped crawlers do not get turns)."""
        extra = "" if include_stopped else " AND stopped_at IS NULL"
        return self.query("SELECT id, name, owner, chain_id FROM crawlers WHERE chain_id IS NOT NULL" + extra +
                          " ORDER BY chain_id")

    def mark_stopped(self, chain_id: int, ts: float) -> None:
        self.execute("UPDATE crawlers SET stopped_at=COALESCE(stopped_at, ?), status='idle', current_url=NULL "
                     "WHERE chain_id=?", (ts, chain_id))

    def upsert_registered(self, chain_id: int, name: str, owner: str, spawned_at: float) -> str:
        cid = f"x{chain_id}"  # chain crawlers live in their own id space and cannot clash with team crawlers
        self.execute(
            "INSERT INTO crawlers(id, name, owner, created_at, chain_id) VALUES (?,?,?,?,?) "
            "ON CONFLICT(id) DO NOTHING", (cid, name, owner, spawned_at, chain_id))
        return cid

    def meta_get(self, key: str, default: str | None = None) -> str | None:
        r = self.query("SELECT value FROM meta WHERE key=?", (key,))
        return r[0]["value"] if r else default

    def meta_set(self, key: str, value: str) -> None:
        self.execute("INSERT INTO meta(key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     (key, value))

    # ---- kuyruk ----
    # ---- quality rules ----
    def line_counts(self, domain: str, keys: list[int]) -> dict[int, int]:
        out: dict[int, int] = {}
        with self._lock:
            for i in range(0, len(keys), 500):
                chunk = keys[i:i + 500]
                q = ",".join("?" * len(chunk))
                out.update((r[0], r[1]) for r in self._conn.execute(
                    f"SELECT k, pages FROM site_lines WHERE domain=? AND k IN ({q})", (domain, *chunk)))
        return out

    def add_lines(self, domain: str, keys: list[int]) -> None:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                self._conn.executemany(
                    "INSERT INTO site_lines(domain, k, pages) VALUES (?,?,1) "
                    "ON CONFLICT(domain, k) DO UPDATE SET pages=pages+1", [(domain, k) for k in keys])
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def site_texts(self, domain: str, limit: int = 3000) -> list[str]:
        return [r[0] for r in self.query("SELECT text FROM documents WHERE domain=? ORDER BY id DESC LIMIT ?",
                                         (domain, limit))]

    def enqueue(self, url: str, domain: str, depth: int, priority: float, source: str | None) -> bool:
        cur = self.execute(
            "INSERT OR IGNORE INTO frontier(url, domain, depth, priority, source, added_at) VALUES (?,?,?,?,?,?)",
            (url, domain, depth, priority, source, time.time()),
        )
        return cur.rowcount > 0

    def lease_next(self, crawler_id: str, busy_domains: set[str], lease_timeout_s: float = 300) -> sqlite3.Row | None:
        """Lease the highest-priority URL from a domain that is not busy."""
        now = time.time()
        with self._lock:
            # reclaim expired leases (from crashed crawlers)
            self._conn.execute(
                "UPDATE frontier SET state='queued', leased_by=NULL WHERE state='leased' AND leased_at < ?",
                (now - lease_timeout_s,),
            )
            placeholders = ",".join("?" * len(busy_domains)) or "''"
            row = self._conn.execute(
                f"SELECT * FROM frontier WHERE state='queued' AND domain NOT IN ({placeholders}) "
                "ORDER BY priority DESC, added_at LIMIT 1",
                tuple(busy_domains),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE frontier SET state='leased', leased_by=?, leased_at=?, attempts=attempts+1 WHERE url=?",
                (crawler_id, now, row["url"]),
            )
            return row

    def finish(self, url: str, state: str) -> None:
        self.execute("UPDATE frontier SET state=?, leased_by=NULL WHERE url=?", (state, url))

    def domain_count(self, domain: str) -> int:
        r = self.query("SELECT COUNT(*) c FROM frontier WHERE domain=? AND state IN ('done','leased')", (domain,))
        return r[0]["c"]

    def queued_count(self) -> int:
        return self.query("SELECT COUNT(*) c FROM frontier WHERE state='queued'")[0]["c"]

    # ---- events ----
    def log_event(self, crawler_id: str, url: str, outcome: str, relevance: float | None = None,
                  est_tokens: int | None = None, detail: str | None = None, title: str | None = None,
                  excerpt: str | None = None, terms: list[str] | None = None) -> None:
        self.execute(
            "INSERT INTO events(ts, crawler_id, url, outcome, relevance, est_tokens, detail, title, excerpt, terms) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            (time.time(), crawler_id, url, outcome, relevance, est_tokens, detail, title, excerpt,
             json.dumps(terms) if terms is not None else None),
        )

    # ---- istatistik ----
    def stats(self) -> dict:
        q = lambda s: self.query(s)[0][0]
        outcomes = {r["outcome"]: r["c"] for r in self.query("SELECT outcome, COUNT(*) c FROM events GROUP BY outcome")}
        per_crawler = [
            dict(r) for r in self.query(
                "SELECT c.id, c.name, c.owner, c.status, "
                "COUNT(d.id) AS docs, COALESCE(SUM(d.est_tokens),0) AS tokens "
                "FROM crawlers c LEFT JOIN documents d ON d.crawler_id=c.id GROUP BY c.id ORDER BY tokens DESC"
            )
        ]
        return {
            "pages_read": q("SELECT COUNT(*) FROM events"),
            "docs_kept": q("SELECT COUNT(*) FROM documents"),
            "dataset_tokens": q("SELECT COALESCE(SUM(est_tokens),0) FROM documents"),
            "domains": q("SELECT COUNT(DISTINCT domain) FROM documents"),
            "queued": self.queued_count(),
            "outcomes": outcomes,
            "crawlers": per_crawler,
        }

    def to_json(self, obj) -> str:
        return json.dumps(obj, ensure_ascii=False, indent=2)
