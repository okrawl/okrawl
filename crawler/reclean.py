"""Apply the quality rules (quality.py) to pages kept earlier on a day that is not yet posted on chain, so the whole
day follows the same rules. Days already posted are never touched: their dataset root is on chain.

    python -m crawler reclean 2027-01-01            report only
    python -m crawler reclean 2027-01-01 --apply    change the database (stop the crawler first)

Every kept page of the day, in the order it came in, goes through the same steps as a new page: menus and footers
are removed (the site's line counts are first built from all earlier pages), then the thin, relevance, junk,
language and large-page rules. A page that fails moves unchanged to rejected_documents (with the reason) or, when it
is not English, to other_language_documents; a cleaned page is updated in place; a large page is replaced by its new
parts. A public record without page text is written to <data>/rejected/<day>-quality.json."""
from __future__ import annotations

import json
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

from . import quality as Q
from .dedupe import MinHasher, lsh_buckets, sha256_text
from .extract import Extracted, estimate_tokens
from .relevance import lexicon_score


def _day_bounds(day: str) -> tuple[float, float]:
    a = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    return a, a + 86400


def seed_site_lines(store, before: float) -> int:
    """Build site_lines from every page kept before `before` (once: skipped when the table has rows)."""
    if store.query("SELECT 1 FROM site_lines LIMIT 1"):
        return 0
    n = 0
    for r in store.query("SELECT domain, text FROM documents WHERE fetched_at < ? ORDER BY fetched_at", (before,)):
        keys = sorted({k for k in map(Q.line_key, r["text"].split("\n")) if k is not None})
        store.add_lines(r["domain"], keys)
        n += 1
    return n


def _remove(store, doc, reason: str, table: str = "rejected_documents") -> None:
    if table == "rejected_documents":
        store.execute("INSERT INTO rejected_documents SELECT *, ?, ? FROM documents WHERE id=?",
                      (reason, time.time(), doc["id"]))
    else:
        store.execute(
            "INSERT OR IGNORE INTO other_language_documents(url, domain, title, kind, text, words, est_tokens, "
            "relevance, sha256, crawler_id, fetched_at) SELECT url, domain, title, kind, text, words, est_tokens, "
            "relevance, sha256, crawler_id, fetched_at FROM documents WHERE id=?", (doc["id"],))
    store.execute("DELETE FROM lsh_buckets WHERE doc_id=?", (doc["id"],))
    store.execute("DELETE FROM documents WHERE id=?", (doc["id"],))


def already_posted(data_dir: Path, day: str) -> bool:
    """True when the day's reward file exists (on any network) or the day is older than yesterday."""
    a, _ = _day_bounds(day)
    epoch = int(a) // 86400
    if epoch < int(time.time()) // 86400 - 1:
        return True
    return any(p.name == f"{epoch}.json" for p in (data_dir / "rewards").rglob("*.json"))


def reclean_day(store, pipeline, settings, day: str, apply: bool, data_dir: Path | None = None) -> dict:
    a, b = _day_bounds(day)
    if data_dir is not None and already_posted(data_dir, day):
        raise SystemExit(f"{day} has a reward file or is too old: its dataset root may be on chain, not touching it")
    if apply:
        seed_site_lines(store, a)
    names = {r["id"]: r["name"] for r in store.query("SELECT id, name FROM crawlers")}
    docs = store.query("SELECT * FROM documents WHERE fetched_at >= ? AND fetched_at < ? ORDER BY fetched_at, id",
                       (a, b))
    record, summary = [], {"pages": len(docs), "cleaned": 0, "tokens_before": 0, "tokens_after": 0}

    def note(doc, outcome, tokens_after, detail=""):
        summary[outcome] = summary.get(outcome, 0) + 1
        if outcome != "kept":
            record.append({"doc_id": doc["id"], "url": doc["url"], "crawler": names.get(doc["crawler_id"]),
                           "est_tokens": doc["est_tokens"], "outcome": outcome, "tokens_after": tokens_after,
                           "detail": detail})

    for doc in docs:
        summary["tokens_before"] += doc["est_tokens"]
        domain = doc["domain"]
        text, keys = Q.strip_boilerplate(doc["text"], lambda ks: store.line_counts(domain, ks))
        ex = Extracted(title=doc["title"] or "", text=text, links=[], kind=doc["kind"])
        tokens = estimate_tokens(text)
        if ex.words < settings.min_words:
            note(doc, "thin", 0, f"{ex.words} words after removing menus and footers")
            apply and _remove(store, doc, "too short once menus, footers and cookie lines are removed")
            continue
        verdict = lexicon_score(text, ex.title)
        if not verdict.keep(settings.relevance_threshold):
            note(doc, "offtopic", 0, f"relevance {verdict.score:.2f} without menus and footers")
            apply and _remove(store, doc, "off-topic once menus, footers and cookie lines are removed")
            continue
        js = Q.junk_share(text)
        if js > Q.JUNK_MAX_SHARE:
            note(doc, "junk", 0, f"{js:.0%} hex, addresses or numbers")
            apply and _remove(store, doc, "mostly hex strings, addresses or numbers")
            continue
        if not Q.is_english(text):
            note(doc, "non_english", 0)
            if apply:
                _remove(store, doc, "", table="other_language_documents")
                store.add_lines(domain, keys)
            continue
        if tokens > Q.MAX_PAGE_TOKENS:
            uniq = Q.unique_shingle_share(text)
            if uniq < Q.REPEAT_MIN_UNIQUE:
                note(doc, "repetitive", 0, f"{uniq:.0%} unique")
                apply and _remove(store, doc, "over 200,000 tokens and mostly repeated content")
                continue
            known: set[int] = set()
            for r in store.query("SELECT text FROM documents WHERE domain=? AND id<>? ORDER BY id DESC LIMIT 3000",
                                 (domain, doc["id"])):
                known |= Q.shingles(r["text"])
            parts = Q.split_parts(text)
            new = []
            for i, part in enumerate(parts, 1):
                if Q.overlap_share(part, known) >= Q.COPY_MIN_OVERLAP or Q.junk_share(part) > Q.JUNK_MAX_SHARE:
                    continue
                new.append((i, part))
                known |= Q.shingles(part)
            kept = 0
            if apply:
                _remove(store, doc, f"split into {len(parts)} parts of about {Q.PART_TOKENS:,} tokens")
                for i, part in new:
                    px = Extracted(title=ex.title, text=part, links=[], kind=doc["kind"])
                    out = pipeline._store(f"{doc['url']}#part-{i}", domain, f"{ex.title} (part {i} of {len(parts)})",
                                          px, verdict, doc["crawler_id"], fetched_at=doc["fetched_at"])
                    if out.outcome == "kept":
                        kept += out.est_tokens or 0
                if new:
                    store.add_lines(domain, keys)
            else:
                kept = sum(estimate_tokens(p) for _, p in new)
            summary["tokens_after"] += kept
            note(doc, "split", kept, f"{len(parts)} parts, {len(new)} new")
            continue
        if text != doc["text"]:
            summary["cleaned"] += 1
            if apply:
                sig = MinHasher(settings.minhash_perm).signature(text)
                try:
                    store.execute("UPDATE documents SET text=?, words=?, est_tokens=?, sha256=?, minhash=? WHERE id=?",
                                  (text, ex.words, tokens, sha256_text(text), MinHasher.to_bytes(sig), doc["id"]))
                except sqlite3.IntegrityError:  # once cleaned, it is the same text as another page
                    note(doc, "duplicate", 0, "same text as another page once menus and footers are removed")
                    _remove(store, doc, "same text as another kept page once menus and footers are removed")
                    continue
                store.execute("DELETE FROM lsh_buckets WHERE doc_id=?", (doc["id"],))
                for band, bucket in lsh_buckets(sig, settings.minhash_bands):
                    store.execute("INSERT OR IGNORE INTO lsh_buckets(band, bucket, doc_id) VALUES (?,?,?)",
                                  (band, bucket, doc["id"]))
        if apply:
            store.add_lines(domain, keys)
        summary["tokens_after"] += tokens
        note(doc, "kept", tokens)

    if apply and data_dir is not None:
        out = data_dir / "rejected" / f"{day}-quality.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"day": day, "applied_at": datetime.now(timezone.utc).isoformat(),
                                   "rules": "crawler/quality.py", "summary": summary, "pages": record}, indent=1))
    return {"summary": summary, "record": record}
