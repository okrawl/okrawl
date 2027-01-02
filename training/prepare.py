"""Prepares a dataset for training.

1. Reads the manifest and recomputes every shard's SHA-256 hash and the Merkle root, so the root written into the
   model card belongs to the data actually used.
2. Caps each site's share of the mix (default 3% of the text), so one big site or forum cannot dominate the model.
   The dataset itself keeps every document; only the training mix leaves the surplus out.
3. Removes personal or secret data such as email addresses, IP addresses and API keys.
4. Trains a byte-level BPE tokenizer on this data only.
5. Tokenizes the documents into train.bin / val.bin (uint16).

Output folder: tokenizer.json, train.bin, val.bin, meta.json
"""
from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Iterator

import numpy as np

EOS = "<|endoftext|>"
PAD = "<|pad|>"
SPECIALS = [EOS, PAD]

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_SECRET = re.compile(
    r"\b(?:sk-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{30,}|xox[abp]-[A-Za-z0-9-]{20,}|AKIA[0-9A-Z]{16}|"
    r"AIza[0-9A-Za-z_-]{35})\b")
# 64-digit hex values explicitly labelled as keys, such as "private key: 0x…".
# Transaction and block hashes look the same, so unlabelled values are left alone.
_LABELED_KEY = re.compile(r"(?i)(private[ _-]?key|secret[ _-]?key|priv[ _-]?key)(\W{0,6})(0x)?[0-9a-f]{64}\b")


def scrub(text: str) -> tuple[str, int]:
    n = 0
    for pat, rep in ((_EMAIL, "[email]"), (_IPV4, "[ip]"), (_SECRET, "[secret]")):
        text, k = pat.subn(rep, text)
        n += k
    text, k = _LABELED_KEY.subn(lambda m: f"{m.group(1)}{m.group(2)}[secret]", text)
    return text, n + k


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest_path: Path) -> dict:
    from crawler.export import merkle_root

    m = json.loads(manifest_path.read_text())
    base = manifest_path.parent
    for s in m["shards"]:
        got = _sha256_file(base / s["file"])
        if got != s["sha256"]:
            raise SystemExit(f"Shard is corrupt or modified: {s['file']} (expected {s['sha256'][:12]}…, found {got[:12]}…)")
    root = merkle_root([s["sha256"] for s in m["shards"]])
    if root != m["merkle_root"]:
        raise SystemExit("The manifest's Merkle root does not match its shards.")
    return m


def iter_docs(manifest: dict, base: Path) -> Iterator[dict]:
    for s in manifest["shards"]:
        with gzip.open(base / s["file"], "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def doc_text(d: dict) -> str:
    title = (d.get("title") or "").strip()
    body = (d.get("text") or "").strip()
    return f"{title}\n\n{body}" if title and not body.startswith(title) else body


def is_val(d: dict, val_fraction: float) -> bool:
    """Splits by content, so the same document always lands on the same side."""
    return int(doc_key(d)[:8], 16) / 0xFFFFFFFF < val_fraction


def doc_key(d: dict) -> str:
    return d.get("sha256") or hashlib.sha256(doc_text(d).encode()).hexdigest()


def site_budget(sizes: dict[str, int], cap: float) -> float | None:
    """The most text one site may give so that no site is more than `cap` of the capped mix: B = cap * sum(min(size,
    B)). None when no site is over the cap, or when there are too few sites for the cap to make sense (the budget
    would remove more than half of all text)."""
    total = sum(sizes.values())
    if cap <= 0 or not total or max(sizes.values()) <= cap * total:
        return None
    b = cap * total
    for _ in range(200):
        nb = cap * sum(min(v, b) for v in sizes.values())
        if abs(nb - b) <= 1e-9 * total:
            break
        b = nb
    if sum(min(v, b) for v in sizes.values()) < 0.5 * total:
        return None
    return b


def site_cap_exclusions(manifest: dict, base: Path, cap: float) -> tuple[set[str], dict]:
    """Documents left out of the mix by the site cap. Within an over-cap site, documents are taken in a fixed order
    from a hash of their content (the same documents every time), until the site's budget is used."""
    per_site: dict[str, list[tuple[str, int]]] = {}
    for d in iter_docs(manifest, base):
        per_site.setdefault(d.get("domain") or "", []).append((doc_key(d), len(doc_text(d))))
    sizes = {site: sum(n for _, n in docs) for site, docs in per_site.items()}
    budget = site_budget(sizes, cap)
    report = {"cap": cap, "capped_sites": {}, "docs_left_out": 0, "chars_left_out": 0}
    out: set[str] = set()
    if budget is None:
        return out, report
    for site, docs in per_site.items():
        if sizes[site] <= budget:
            continue
        used = 0
        for key, n in sorted(docs, key=lambda kn: hashlib.sha256(kn[0].encode()).hexdigest()):
            if used + n > budget and used > 0:
                out.add(key)
                report["docs_left_out"] += 1
                report["chars_left_out"] += n
            else:
                used += n
        report["capped_sites"][site] = {"before": round(sizes[site] / sum(sizes.values()), 4), "kept_chars": used}
    return out, report


def train_tokenizer(texts: Iterator[str], vocab_size: int, out_dir: Path):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

    tok = Tokenizer(models.BPE(byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(str(out_dir / "tokenizer.json"))
    return tok


def prepare(manifest_path: Path, out_dir: Path, vocab_size: int = 32000, val_fraction: float = 0.01,
            tokenizer_docs: int = 200_000, batch: int = 512, log=print, site_cap: float = 0.03) -> dict:
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(manifest_path)
    base = manifest_path.parent
    log(f"Manifest verified: {manifest['version']}, {manifest['docs']} documents, root {manifest['merkle_root'][:16]}…")
    left_out, cap_report = site_cap_exclusions(manifest, base, site_cap)
    if cap_report["capped_sites"]:
        names = ", ".join(f"{k} ({v['before']:.1%})" for k, v in cap_report["capped_sites"].items())
        log(f"Site cap {site_cap:.0%}: {len(cap_report['capped_sites'])} sites capped ({names}); "
            f"{cap_report['docs_left_out']} documents left out of the mix")
    else:
        log(f"Site cap {site_cap:.0%}: no site is over it")

    # 1) Tokenizer: learned from the first `tokenizer_docs` training documents
    def tok_texts():
        n = 0
        for d in iter_docs(manifest, base):
            if is_val(d, val_fraction) or doc_key(d) in left_out:
                continue
            yield scrub(doc_text(d))[0]
            n += 1
            if n >= tokenizer_docs:
                return

    tok = train_tokenizer(tok_texts(), vocab_size, out_dir)
    real_vocab = tok.get_vocab_size()
    if real_vocab > 65535:
        raise SystemExit("vocabulary must be below 65535 for the uint16 file format")
    eos_id = tok.token_to_id(EOS)
    log(f"Tokenizer trained: {real_vocab} tokens")

    # 2) Tokenize and write
    counts = {"train": 0, "val": 0}
    docs = {"train": 0, "val": 0}
    scrubbed = 0
    files = {k: open(out_dir / f"{k}.bin", "wb") for k in counts}
    pending = {"train": [], "val": []}

    def flush(split):
        if not pending[split]:
            return
        enc = tok.encode_batch(pending[split], add_special_tokens=False)
        ids = []
        for e in enc:
            ids.extend(e.ids)
            ids.append(eos_id)
        arr = np.asarray(ids, dtype=np.uint16)
        arr.tofile(files[split])
        counts[split] += len(arr)
        pending[split] = []

    try:
        for d in iter_docs(manifest, base):
            if doc_key(d) in left_out:
                continue
            split = "val" if is_val(d, val_fraction) else "train"
            text, n = scrub(doc_text(d))
            scrubbed += n
            if not text:
                continue
            pending[split].append(text)
            docs[split] += 1
            if len(pending[split]) >= batch:
                flush(split)
        for s in pending:
            flush(s)
    finally:
        for f in files.values():
            f.close()

    if counts["val"] == 0:
        # Very small datasets can leave the validation split empty: take it from the end of the training data
        tr = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
        cut = max(1, int(len(tr) * max(val_fraction, 0.05)))
        tr[-cut:].tofile(out_dir / "val.bin")
        tr[:-cut].tofile(out_dir / "train.bin")
        counts = {"train": len(tr) - cut, "val": cut}
        log("Warning: the validation split was empty; it was taken from the end of the training data.")

    meta = {
        "dataset_version": manifest["version"],
        "merkle_root": manifest["merkle_root"],
        "manifest_sha256": _sha256_file(manifest_path),
        "docs": docs,
        "tokens": counts,
        "domains": manifest.get("domains"),
        "contributors": len(manifest.get("contributors", [])),
        "vocab_size": real_vocab,
        "eos_id": eos_id,
        "pad_id": tok.token_to_id(PAD),
        "scrubbed_spans": scrubbed,
        "site_cap": cap_report,
        "dtype": "uint16",
        "created_at": int(time.time()),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log(f"Ready: {counts['train']:,} training tokens, {counts['val']:,} validation tokens, "
        f"{scrubbed} secrets removed ({time.time() - t0:.1f} s)")
    return meta
