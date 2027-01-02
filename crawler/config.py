"""Settings, overridable with environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _pairs(value: str) -> dict[str, float]:
    """Reads "a.com=15,b.org=10" as {"a.com": 15.0, "b.org": 10.0}."""
    out = {}
    for part in value.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = float(v)
    return out


@dataclass
class Settings:
    # Dosyalar
    data_dir: Path = Path(_env("CRAWL_DATA_DIR", "data"))

    # Browser
    chrome_path: str | None = os.environ.get("CRAWL_CHROME_PATH") or None  # None = Playwright's bundled Chromium
    user_agent: str = _env(
        "CRAWL_USER_AGENT",
        "OKrawl/0.1 (+https://okrawl.fun; dataset for an open crypto LLM)",
    )
    page_timeout_ms: int = int(_env("CRAWL_PAGE_TIMEOUT_MS", "20000"))
    max_page_bytes: int = int(_env("CRAWL_MAX_PAGE_BYTES", str(8 * 1024 * 1024)))
    # a browser context grows with every page it opens (Chromium renderers, the Playwright driver); after this many
    # pages it is closed and a fresh one opened, so memory stays flat. 0 = never.
    recycle_pages: int = int(_env("CRAWL_RECYCLE_PAGES", "50"))
    # only the text is needed: pictures, video, audio, fonts and subtitles are never downloaded
    block_resources: tuple[str, ...] = ("image", "media", "font", "texttrack", "manifest")
    block_trackers: bool = _env("CRAWL_BLOCK_TRACKERS", "1") == "1"  # ads, analytics, chat widgets, consent pop-ups

    # Politeness
    respect_robots: bool = _env("CRAWL_RESPECT_ROBOTS", "1") == "1"
    per_domain_delay_s: float = float(_env("CRAWL_DOMAIN_DELAY_S", "2.0"))
    max_pages_per_domain: int = int(_env("CRAWL_MAX_PER_DOMAIN", "500"))
    # sites whose pages are mostly kept may give many more pages; sites whose pages are mostly rejected stop early
    high_max_per_domain: int = int(_env("CRAWL_HIGH_MAX_PER_DOMAIN", "20000"))
    low_max_per_domain: int = int(_env("CRAWL_LOW_MAX_PER_DOMAIN", "200"))
    # after "too many requests" answers a site's wait grows (doubling) up to this and stays until it recovers
    max_domain_delay_s: float = float(_env("CRAWL_MAX_DOMAIN_DELAY_S", "60"))
    # sites known to limit crawlers: at least this many seconds between requests ("site=seconds,site=seconds")
    slow_sites: dict = field(default_factory=lambda: _pairs(_env(
        "CRAWL_SLOW_SITES", "coinmarketcap.com=15,web.archive.org=15")))
    max_depth: int = int(_env("CRAWL_MAX_DEPTH", "4"))

    # Relevance filter
    relevance_threshold: float = float(_env("CRAWL_RELEVANCE_THRESHOLD", "0.35"))
    min_words: int = int(_env("CRAWL_MIN_WORDS", "80"))
    # LLM judge (optional, any OpenAI-compatible API: DeepSeek, OpenRouter, etc.)
    llm_base_url: str | None = os.environ.get("CRAWL_LLM_BASE_URL") or None
    llm_api_key: str | None = os.environ.get("CRAWL_LLM_API_KEY") or None
    llm_model: str = _env("CRAWL_LLM_MODEL", "deepseek-chat")
    # Only borderline pages go to the LLM, which keeps costs low
    llm_band: tuple[float, float] = (0.15, 0.6)

    # Deduplication (MinHash)
    minhash_perm: int = 128
    minhash_bands: int = 32  # 32 bands x 4 rows catches ~0.7+ similarity
    near_dup_threshold: float = 0.8

    # Dataset
    shard_max_docs: int = int(_env("CRAWL_SHARD_MAX_DOCS", "5000"))

    extra: dict = field(default_factory=dict)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "crawl.sqlite"

    def ensure_dirs(self) -> None:
        (self.data_dir / "shards").mkdir(parents=True, exist_ok=True)
        (self.data_dir / "events").mkdir(parents=True, exist_ok=True)
