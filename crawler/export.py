"""Splits the dataset into training-ready shards and writes a verifiable manifest.

The manifest holds each shard's SHA-256 hash and a Merkle root over all of them. Daily roots go to X Layer and each
crawler's contribution is signed post-quantum, so anyone can check the claim "the model saw exactly this data".
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from pathlib import Path

from .store import Store


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merkle_root(leaves_hex: list[str]) -> str:
    """Binary Merkle tree using sha256 instead of keccak (the sha256 precompile is cheap on chain too)."""
    if not leaves_hex:
        return "0" * 64
    level = [bytes.fromhex(h) for h in leaves_hex]
    while len(level) > 1:
        if len(level) % 2:
            level.append(level[-1])
        level = [hashlib.sha256(level[i] + level[i + 1]).digest() for i in range(0, len(level), 2)]
    return level[0].hex()


def export_dataset(store: Store, out_dir: Path, shard_max_docs: int, version: str) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = store.query("SELECT id, url, domain, title, kind, text, est_tokens, relevance, judge, sha256, crawler_id, "
                       "fetched_at FROM documents ORDER BY id")
    shards, per_crawler = [], {}
    for start in range(0, len(rows), shard_max_docs):
        chunk = rows[start:start + shard_max_docs]
        name = f"{version}-{len(shards):05d}.jsonl.gz"
        path = out_dir / name
        with gzip.open(path, "wt", encoding="utf-8", compresslevel=6) as f:
            for r in chunk:
                f.write(json.dumps({
                    "id": r["id"], "url": r["url"], "domain": r["domain"], "title": r["title"], "kind": r["kind"],
                    "text": r["text"], "sha256": r["sha256"], "crawler": r["crawler_id"],
                }, ensure_ascii=False) + "\n")
                pc = per_crawler.setdefault(r["crawler_id"], {"docs": 0, "tokens": 0})
                pc["docs"] += 1
                pc["tokens"] += r["est_tokens"]
        ids = [r["id"] for r in chunk]
        store.execute(f"UPDATE documents SET shard=? WHERE id IN ({','.join('?' * len(ids))})", (name, *ids))
        shards.append({"file": name, "docs": len(chunk), "tokens": sum(r["est_tokens"] for r in chunk),
                       "sha256": _sha256_file(path)})

    names = {r["id"]: r["name"] for r in store.query("SELECT id, name FROM crawlers")}
    manifest = {
        "version": version,
        "created_at": int(time.time()),
        "docs": len(rows),
        "est_tokens": sum(s["tokens"] for s in shards),
        "domains": len({r["domain"] for r in rows}),
        "shards": shards,
        "merkle_root": merkle_root([s["sha256"] for s in shards]),
        "contributors": [
            {"crawler_id": cid, "name": names.get(cid, cid), **v}
            for cid, v in sorted(per_crawler.items(), key=lambda kv: -kv[1]["tokens"])
        ],
    }
    (out_dir / f"{version}-manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return manifest
