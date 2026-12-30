"""robots.txt compliance. We do not crawl what sites ask us not to."""
from __future__ import annotations

import asyncio
import time
import urllib.robotparser
from urllib.parse import urlparse

import httpx


class RobotsCache:
    def __init__(self, user_agent: str, ttl_s: float = 6 * 3600):
        self.user_agent = user_agent
        self.ttl = ttl_s
        self._cache: dict[str, tuple[float, urllib.robotparser.RobotFileParser | None]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._client = httpx.AsyncClient(timeout=10, follow_redirects=True, headers={"User-Agent": user_agent})

    async def _load(self, origin: str) -> urllib.robotparser.RobotFileParser | None:
        rp = urllib.robotparser.RobotFileParser()
        try:
            r = await self._client.get(f"{origin}/robots.txt")
        except Exception:
            return None  # treat as allowed if unreachable (common practice)
        if r.status_code in (401, 403):
            rp.parse(["User-agent: *", "Disallow: /"])
        elif r.status_code >= 400:
            return None
        else:
            rp.parse(r.text.splitlines())
        return rp

    async def allowed(self, url: str) -> bool:
        p = urlparse(url)
        origin = f"{p.scheme}://{p.netloc}"
        lock = self._locks.setdefault(origin, asyncio.Lock())
        async with lock:
            hit = self._cache.get(origin)
            if hit is None or time.time() - hit[0] > self.ttl:
                hit = (time.time(), await self._load(origin))
                self._cache[origin] = hit
        rp = hit[1]
        return True if rp is None else rp.can_fetch(self.user_agent, url)

    def crawl_delay(self, url: str) -> float | None:
        p = urlparse(url)
        hit = self._cache.get(f"{p.scheme}://{p.netloc}")
        if hit and hit[1]:
            d = hit[1].crawl_delay(self.user_agent)
            return float(d) if d else None
        return None

    async def aclose(self) -> None:
        await self._client.aclose()
