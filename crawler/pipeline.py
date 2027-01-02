"""Processes a fetched page: extract → strip menus and footers → thin check → relevance → junk check → language
→ (large pages: repetition check, split into parts) → exact copy → near copy → store."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, replace

from . import quality as Q

from .config import Settings
from .dedupe import MinHasher, lsh_buckets, sha256_text
from .extract import Extracted, estimate_tokens, extract_html, extract_pdf
from .fetcher import FetchResult
from .relevance import RelevanceFilter
from .store import Store


@dataclass
class Outcome:
    outcome: str  # kept | offtopic | listing | duplicate | near_duplicate | thin | junk | repetitive | non_english | error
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
        from .urls import domain_of
        domain = domain_of(res.url)

        # menus, footers and cookie lines are removed before anything is checked or counted
        text, line_keys = Q.strip_boilerplate(ex.text, lambda ks: self.store.line_counts(domain, ks))
        ex = replace(ex, text=text)

        if ex.words < self.s.min_words:
            return Outcome("thin", detail=f"{ex.words} words", extracted=ex)

        verdict = await self.rel.score(ex.title, ex.text)
        if not verdict.keep(self.s.relevance_threshold):
            return Outcome("offtopic", verdict.score, detail=verdict.reason, extracted=ex)

        if Q.is_listing(res.url, ex.title):   # its links are still followed (see worker), the page is not kept
            return Outcome("listing", verdict.score, detail=Q.LISTING_REASON, extracted=ex)

        js = Q.junk_share(ex.text)
        if js > Q.JUNK_MAX_SHARE:
            return Outcome("junk", verdict.score, detail=f"{js:.0%} hex, addresses or numbers", extracted=ex)

        if not Q.is_english(ex.text):
            return self._store_other_language(res, ex, domain, verdict, crawler_id, line_keys)

        tokens = estimate_tokens(ex.text)
        if tokens > Q.MAX_PAGE_TOKENS:
            return await self._large(res, ex, domain, verdict, crawler_id, tokens, line_keys)

        out = self._store(res.url, domain, ex.title, ex, verdict, crawler_id)
        if out.outcome == "kept":
            self.store.add_lines(domain, line_keys)
        return out

    def _store(self, url: str, domain: str, title: str, ex: Extracted, verdict, crawler_id: str,
               fetched_at: float | None = None) -> Outcome:
        """Exact copy → near copy → store one document."""
        digest = sha256_text(ex.text)
        if self.store.query("SELECT 1 FROM documents WHERE sha256=?", (digest,)):
            return Outcome("duplicate", verdict.score, extracted=ex)

        sig = self.mh.signature(ex.text)
        dup = self._near_duplicate_of(sig)
        if dup is not None:
            return Outcome("near_duplicate", verdict.score, detail=f"of doc {dup}", extracted=ex)

        tokens = estimate_tokens(ex.text)
        cur = self.store.execute(
            "INSERT OR IGNORE INTO documents(url, domain, title, kind, text, words, est_tokens, relevance, judge, "
            "sha256, minhash, crawler_id, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (url, domain, title[:500], ex.kind, ex.text, ex.words, tokens, verdict.score,
             verdict.judge, digest, MinHasher.to_bytes(sig), crawler_id, fetched_at or time.time()),
        )
        if cur.rowcount == 0:  # another crawler stored the same content at the same moment
            return Outcome("duplicate", verdict.score, extracted=ex)
        doc_id = cur.lastrowid
        for band, bucket in lsh_buckets(sig, self.s.minhash_bands):
            self.store.execute("INSERT OR IGNORE INTO lsh_buckets(band, bucket, doc_id) VALUES (?,?,?)", (band, bucket, doc_id))
        return Outcome("kept", verdict.score, tokens, verdict.reason, ex)

    def _store_other_language(self, res, ex: Extracted, domain: str, verdict, crawler_id: str, line_keys) -> Outcome:
        """Crypto pages in another language are kept apart: not in the English training set, not counted for rewards."""
        cur = self.store.execute(
            "INSERT OR IGNORE INTO other_language_documents(url, domain, title, kind, text, words, est_tokens, "
            "relevance, sha256, crawler_id, fetched_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (res.url, domain, ex.title[:500], ex.kind, ex.text, ex.words, estimate_tokens(ex.text), verdict.score,
             sha256_text(ex.text), crawler_id, time.time()))
        if cur.rowcount:
            self.store.add_lines(domain, line_keys)
        return Outcome("non_english", verdict.score, detail="stored apart, not in the English set", extracted=ex)

    async def _large(self, res, ex: Extracted, domain: str, verdict, crawler_id: str, tokens: int,
                     line_keys) -> Outcome:
        """A page over MAX_PAGE_TOKENS: rejected when it mostly repeats itself; otherwise split into parts. A part
        that is mostly on the same site already (e.g. an llms-full.txt of docs we have page by page) is a copy; the
        others go through the same junk and copy checks as any page."""
        uniq = Q.unique_shingle_share(ex.text)
        if uniq < Q.REPEAT_MIN_UNIQUE:
            return Outcome("repetitive", verdict.score, detail=f"{tokens:,} tokens, {uniq:.0%} unique", extracted=ex)

        def known_on_site() -> set[int]:
            known: set[int] = set()
            for t in self.store.site_texts(domain):
                known |= Q.shingles(t)
            return known
        known = await asyncio.to_thread(known_on_site)
        parts = Q.split_parts(ex.text)
        n, kept_tokens, kept_parts = len(parts), 0, 0
        for i, part in enumerate(parts, 1):
            if Q.overlap_share(part, known) >= Q.COPY_MIN_OVERLAP or Q.junk_share(part) > Q.JUNK_MAX_SHARE:
                continue
            px = replace(ex, text=part)
            out = self._store(f"{res.url}#part-{i}", domain, f"{ex.title} (part {i} of {n})", px, verdict,
                              crawler_id)
            if out.outcome == "kept":
                kept_parts += 1
                kept_tokens += out.est_tokens or 0
                known |= Q.shingles(part)
        detail = f"{tokens:,} tokens split into {n} parts: {kept_parts} new, {n - kept_parts} copies or data"
        if not kept_parts:
            return Outcome("duplicate", verdict.score, detail=detail, extracted=ex)
        self.store.add_lines(domain, line_keys)
        return Outcome("kept", verdict.score, kept_tokens, detail, ex)
