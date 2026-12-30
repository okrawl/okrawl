"""Deduplication: exact (SHA-256) and near copies (MinHash + LSH).

Training on the same text many times makes a model memorise it, so this is one of the most important parts of the
pipeline. No external dependency: MinHash is computed here.
"""
from __future__ import annotations

import hashlib
import re
import struct

import numpy as np

# Largest prime below 2^32. With a, b < 2^31 and x < 2^32, a*x + b < 2^63, so uint64 does not overflow.
_PRIME = np.uint64(4294967291)
_MAX32 = np.uint64(0xFFFFFFFF)
_WORD = re.compile(r"\w+", re.U)


def normalize_for_hash(text: str) -> str:
    return " ".join(_WORD.findall(text.lower()))


def sha256_text(text: str) -> str:
    return hashlib.sha256(normalize_for_hash(text).encode()).hexdigest()


def shingles(text: str, k: int = 5) -> set[int]:
    words = _WORD.findall(text.lower())
    if len(words) < k:
        words = words + [""] * (k - len(words))
    out = set()
    for i in range(len(words) - k + 1):
        h = hashlib.blake2b(" ".join(words[i:i + k]).encode(), digest_size=4).digest()
        out.add(struct.unpack("<I", h)[0])
    return out


class MinHasher:
    def __init__(self, num_perm: int = 128, seed: int = 1337):
        rng = np.random.default_rng(seed)
        self.num_perm = num_perm
        self.a = rng.integers(1, 1 << 31, size=num_perm, dtype=np.uint64)
        self.b = rng.integers(0, 1 << 31, size=num_perm, dtype=np.uint64)

    def signature(self, text: str) -> np.ndarray:
        sh = np.fromiter(shingles(text), dtype=np.uint64)
        if sh.size == 0:
            return np.full(self.num_perm, _MAX32, dtype=np.uint64)
        # (a*x + b) mod p; minimum per permutation
        hv = (np.outer(sh, self.a) + self.b) % _PRIME
        return hv.min(axis=0).astype(np.uint64)

    @staticmethod
    def jaccard(s1: np.ndarray, s2: np.ndarray) -> float:
        return float(np.mean(s1 == s2))

    @staticmethod
    def to_bytes(sig: np.ndarray) -> bytes:
        return sig.astype("<u4").tobytes()

    @staticmethod
    def from_bytes(b: bytes) -> np.ndarray:
        return np.frombuffer(b, dtype="<u4").astype(np.uint64)


def lsh_buckets(sig: np.ndarray, bands: int) -> list[tuple[int, str]]:
    rows = len(sig) // bands
    out = []
    for b in range(bands):
        chunk = sig[b * rows:(b + 1) * rows].astype("<u4").tobytes()
        out.append((b, hashlib.blake2b(chunk, digest_size=8).hexdigest()))
    return out
