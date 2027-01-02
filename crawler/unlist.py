"""Take listing pages (tag, author and category pages, page 2, 3, ... of a list) out of the dataset: the same rule
new pages follow (quality.is_listing), applied to pages kept before the rule existed.

    python -m crawler unlist            report only
    python -m crawler unlist --apply    change the database (stop the crawler first)

A page that matches moves unchanged to rejected_documents with the reason. Days already posted on chain keep their
proofs: each posted day's document hashes are saved in rewards/leaves/, so okrawl.fun/verify still proves a removed
page was in that day's root, and rewards already paid do not change. A public record without page text is written to
<data>/rejected/<date>-listing.json."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import quality as Q
from .reclean import _remove


def unlist(store, apply: bool, data_dir: Path | None = None) -> dict:
    hits = [dict(r) for r in store.query("SELECT id, url, domain, title, est_tokens, sha256, crawler_id, fetched_at "
                                         "FROM documents ORDER BY id")
            if Q.is_listing(r["url"], r["title"])]
    res = {"pages": len(hits), "tokens": sum(h["est_tokens"] for h in hits), "applied": apply,
           "by_day": {}}
    for h in hits:
        day = time.strftime("%Y-%m-%d", time.gmtime(h["fetched_at"]))
        res["by_day"][day] = res["by_day"].get(day, 0) + 1
    if apply:
        # safe to run again after an interruption: a page already copied to rejected_documents is only deleted
        done = {r["id"] for r in store.query("SELECT id FROM rejected_documents WHERE reason=?", (Q.LISTING_REASON,))}
        for h in hits:
            if h["id"] in done:
                store.execute("DELETE FROM lsh_buckets WHERE doc_id=?", (h["id"],))
                store.execute("DELETE FROM documents WHERE id=?", (h["id"],))
            else:
                _remove(store, h, Q.LISTING_REASON)
        if data_dir is not None:   # every page this rule took out so far, without its text
            rows = store.query("SELECT url, title, est_tokens, sha256, crawler_id, fetched_at, rejected_at "
                               "FROM rejected_documents WHERE reason=? ORDER BY rejected_at", (Q.LISTING_REASON,))
            out = data_dir / "rejected" / f"{time.strftime('%Y-%m-%d', time.gmtime())}-listing.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"reason": Q.LISTING_REASON, "pages": [dict(r) for r in rows]}, indent=1))
            res["record"] = str(out)
    return res
