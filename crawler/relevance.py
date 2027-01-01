"""Scores whether a page is about crypto/web3.

Two layers:
1. Lexicon score (free, fast): weighted term density.
2. LLM judge (optional): called only for borderline pages, which keeps costs low.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

import httpx

# Weight: the more crypto-specific a term is, the higher.
# Generic words like "token", "chain", "network" weigh little because they also appear outside crypto.
LEXICON: dict[str, float] = {
    # core
    "blockchain": 3, "cryptocurrency": 3, "crypto": 2, "web3": 3, "defi": 3, "nft": 2.5, "dao": 2,
    "smart contract": 3, "smart contracts": 3, "on-chain": 2.5, "onchain": 2.5, "off-chain": 2,
    "layer 2": 2.5, "layer-2": 2.5, "rollup": 3, "rollups": 3, "zk-rollup": 3, "zero-knowledge": 2.5, "zkevm": 3,
    "consensus": 1, "proof of stake": 3, "proof-of-stake": 3, "proof of work": 3, "validator": 2, "validators": 2,
    "staking": 2.5, "airdrop": 2.5, "tokenomics": 3, "whitepaper": 1.5, "mainnet": 2.5, "testnet": 2.5,
    "wallet": 1, "private key": 1.5, "seed phrase": 3, "gas fee": 2.5, "gas fees": 2.5, "evm": 3,
    "solidity": 3, "erc-20": 3, "erc20": 3, "erc-721": 3, "bridge": 0.7, "liquidity pool": 3, "amm": 2,
    "dex": 2.5, "stablecoin": 3, "oracle": 1, "mempool": 3, "merkle": 2, "hash rate": 2.5, "halving": 2,
    "multisig": 3, "governance token": 3, "yield farming": 3, "slippage": 2, "memecoin": 3, "bonding curve": 3,
    # networks and assets
    "bitcoin": 3, "ethereum": 3, "solana": 3, "x layer": 3, "xlayer": 3, "okb": 2.5, "okx": 2, "polygon": 1.5,
    "arbitrum": 3, "optimism": 1.5, "op stack": 3, "base chain": 2, "avalanche": 1, "cosmos": 1, "polkadot": 3,
    "uniswap": 3, "aave": 3, "chainlink": 3, "metamask": 3, "usdc": 3, "usdt": 3, "satoshi": 2.5,
    # post-quantum (the project's theme)
    "post-quantum": 1.5, "ml-dsa": 2, "slh-dsa": 2, "dilithium": 1.5, "sphincs": 1.5,
    # generic but related
    "token": 0.6, "tokens": 0.6, "decentralized": 1.5, "ledger": 0.8, "protocol": 0.4, "node": 0.3,
}

# sort by length so longer terms match first
_PATTERN = re.compile(
    r"(?<![\w-])(" + "|".join(re.escape(t) for t in sorted(LEXICON, key=len, reverse=True)) + r")(?![\w-])",
    re.I,
)


@dataclass
class Verdict:
    score: float      # 0..1
    judge: str        # lexicon | llm
    reason: str = ""

    def keep(self, threshold: float) -> bool:
        return self.score >= threshold


def lexicon_score(text: str, title: str = "") -> Verdict:
    words = max(1, len(text.split()))
    hits: dict[str, int] = {}
    for m in _PATTERN.finditer(f"{title}\n{title}\n{text}"):  # the title counts double
        t = m.group(1).lower()
        hits[t] = hits.get(t, 0) + 1
    if not hits:
        return Verdict(0.0, "lexicon", "no terms")
    weight = sum(LEXICON[t] * (1 + math.log(c)) for t, c in hits.items())  # diminishing returns for repeated terms
    distinct = sum(1 for t in hits if LEXICON[t] >= 2)
    density = weight / (words / 100)  # weighted density per 100 words
    # Sigmoid: density ~4 and 3+ distinct strong terms → high confidence
    raw = 1 / (1 + math.exp(-(0.8 * density + 0.6 * distinct - 4.0)))
    top = sorted(hits.items(), key=lambda kv: -LEXICON[kv[0]] * kv[1])[:5]
    return Verdict(round(raw, 4), "lexicon", "top: " + ", ".join(f"{t}×{c}" for t, c in top))


def matched_terms(text: str, limit: int = 12) -> list[str]:
    """Lexicon terms found in the text (lowercase, unique, by weight). The live site highlights them."""
    seen: dict[str, float] = {}
    for m in _PATTERN.finditer(text):
        t = m.group(1).lower()
        if LEXICON[t] >= 1:  # do not highlight weak terms like "token", "node"
            seen[t] = LEXICON[t]
    return [t for t, _ in sorted(seen.items(), key=lambda kv: -kv[1])][:limit]


class LLMJudge:
    """Any OpenAI-compatible endpoint (DeepSeek, OpenRouter, local vLLM...)."""

    PROMPT = (
        "You label web pages for a dataset used to pretrain a crypto-native language model. "
        "Answer with JSON only: {\"crypto\": true|false, \"quality\": 0-1, \"reason\": \"<10 words\"}. "
        "crypto=true only if the page is substantially about blockchain, cryptocurrency, web3, DeFi, NFTs, "
        "or their technology, economics, governance or code. quality is low for spam, SEO filler, "
        "price-prediction clickbait or scam promotions."
    )

    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 30):
        self.client = httpx.AsyncClient(base_url=base_url.rstrip("/"), timeout=timeout,
                                        headers={"Authorization": f"Bearer {api_key}"})
        self.model = model

    async def judge(self, title: str, text: str) -> Verdict | None:
        snippet = text[:3500]
        try:
            r = await self.client.post("/chat/completions", json={
                "model": self.model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": self.PROMPT},
                    {"role": "user", "content": f"TITLE: {title}\n\nTEXT:\n{snippet}"},
                ],
            })
            r.raise_for_status()
            data = json.loads(r.json()["choices"][0]["message"]["content"])
            score = float(data.get("quality", 0.5)) if data.get("crypto") else 0.0
            return Verdict(round(score, 4), "llm", str(data.get("reason", ""))[:120])
        except Exception as e:  # an LLM error must not stop the crawler
            return None

    async def aclose(self) -> None:
        await self.client.aclose()


class RelevanceFilter:
    def __init__(self, llm: LLMJudge | None, band: tuple[float, float]):
        self.llm = llm
        self.band = band

    async def score(self, title: str, text: str) -> Verdict:
        v = lexicon_score(text, title)
        if self.llm and self.band[0] <= v.score <= self.band[1]:
            lv = await self.llm.judge(title, text)
            if lv is not None:
                return lv
        return v
