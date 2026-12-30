"""Processes a fetched page: extract → thin check → relevance → exact copy → near copy → store."""
from __future__ import annotations

import time
from dataclasses import dataclass

from .config import Settings
from .dedupe import MinHasher, lsh_buckets, sha256_text
from .extract import Extracted, estimate_tokens, extract_html, extract_pdf
from .fetcher import FetchResult
from .relevance import RelevanceFilter
from .store import Store


@dataclass
class Outcome:
    outcome: str  # kept | offtopic | duplicate | near_duplicate | thin | error
    relevance: float | None = None
    est_tokens: int | None = None
    detail: str = ""
    extracted: Extracted | None = None


class Pipeline:
    def __init__(self, store: Store, settings: Settings, relevance: RelevanceFilter):
        self.store = store
        self.s = settings
        self.rel = relevance
        self.mh = MinHasher(settings.minhash_perm)

    def extract(self, res: FetchResult) -> Extracted:
        if res.is_pdf:
            return extract_pdf(res.body or b"")
        return extract_html(res.html or "", res.url)

    def _near_duplicate_of(self, sig) -> int | None:
        candidates: set[int] = set()
        for band, bucket in lsh_buckets(sig, self.s.minhash_bands):
            for r in self.store.query("SELECT doc_id FROM lsh_buckets WHERE band=? AND bucket=?", (band, bucket)):
                candidates.add(r["doc_id"])
        for doc_id in candidates:
            row = self.store.query("SELECT minhash FROM documents WHERE id=?", (doc_id,))
            if row and row[0]["minhash"] and MinHasher.jaccard(sig, MinHasher.from_bytes(row[0]["minhash"])) >= self.s.near_dup_threshold:
                return doc_id
        return None

    async def process(self, res: FetchResult, crawler_id: str) -> Outcome:
        try:
            ex = self.extract(res)
        except Exception as e:
            return Outcome("error", detail=f"extract: {e.__class__.__name__}")

        if ex.words < self.s.min_words:
            return Outcome("thin", detail=f"{ex.words} words", extracted=ex)

        verdict = await self.rel.score(ex.title, ex.text)
        if not verdict.keep(self.s.relevance_threshold):
            return Outcome("offtopic", verdict.score, detail=verdict.reason, extracted=ex)

        digest = sha256_text(ex.text)
        if self.store.query("SELECT 1 FROM documents WHERE sha256=?", (digest,)):
            return Outcome("duplicate", verdict.score, extracted=ex)

        sig = self.mh.signature(ex.text)
        dup = self._near_duplicate_of(sig)
        if dup is not None:
            return Outcome("near_duplicate", verdict.score, detail=f"of doc {dup}", extracted=ex)

        tokens = estimate_tokens(ex.text)
        from .urls import domain_of
        cur = self.store.execute(
            "INSERT OR IGNORE INTO documents(url, domain, title, kind, text, words, est_tokens, relevance, judge, "
            "sha256, minhash, crawler_id, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (res.url, domain_of(res.url), ex.title[:500], ex.kind, ex.text, ex.words, tokens, verdict.score,
             verdict.judge, digest, MinHasher.to_bytes(sig), crawler_id, time.time()),
        )
        if cur.rowcount == 0:  # another crawler stored the same content at the same moment
            return Outcome("duplicate", verdict.score, extracted=ex)
        doc_id = cur.lastrowid
        for band, bucket in lsh_buckets(sig, self.s.minhash_bands):
            self.store.execute("INSERT OR IGNORE INTO lsh_buckets(band, bucket, doc_id) VALUES (?,?,?)", (band, bucket, doc_id))
        return Outcome("kept", verdict.score, tokens, verdict.reason, ex)
