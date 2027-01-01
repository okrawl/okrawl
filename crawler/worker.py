"""A crawler, and the orchestrator that coordinates crawlers."""
from __future__ import annotations

import asyncio
import email.utils
import logging
import time
import uuid

from .config import Settings
from .fetcher import BrowserPool, Fetcher
from .pipeline import Pipeline
from .relevance import matched_terms
from .robots import RobotsCache
from .store import Store
from .urls import domain_of, is_crawlable, normalize, priority_for

log = logging.getLogger("crawler")

EXCERPT_CHARS = 420


def make_excerpt(title: str, text: str) -> tuple[str, str]:
    """Short excerpt for the live site: the first ~420 characters of the body, cut at a word boundary.
    Kept as short as a search-engine preview; it does not replace the page itself."""
    body = " ".join(text.split())
    t = " ".join((title or "").split())[:140]
    if body.lower().startswith(t.lower()) and t:
        body = body[len(t):].lstrip(" :-|")
    if len(body) > EXCERPT_CHARS:
        cut = body.rfind(" ", 0, EXCERPT_CHARS)
        body = body[: cut if cut > 200 else EXCERPT_CHARS].rstrip(",;:") + "…"
    return t, body


def _retry_after_s(value: str | None) -> float | None:
    """Retry-After in seconds: either a number of seconds or an HTTP date. None when missing or unreadable."""
    if not value or not value.strip():
        return None
    try:
        return float(value)
    except ValueError:
        pass
    try:
        return email.utils.parsedate_to_datetime(value).timestamp() - time.time()
    except (TypeError, ValueError, OverflowError):
        return None


class DomainScheduler:
    """One crawler per domain at a time, with a delay between requests."""

    BACKOFF_FIRST_S = 60.0   # first pause after a site answers "too many requests"; doubles each time
    BACKOFF_MAX_S = 3600.0

    def __init__(self, delay_s: float):
        self.delay = delay_s
        self.busy: set[str] = set()
        self.next_ok: dict[str, float] = {}
        self.strikes: dict[str, int] = {}
        self.lock = asyncio.Lock()

    def back_off(self, domain: str, retry_after: str | None = None) -> float:
        """The site said "too many requests" (429) or "unavailable" (503): no crawler opens it again until the pause
        is over, so it does not hold a browser. The pause is the site's Retry-After when given, otherwise 1 minute,
        doubling each time up to an hour; a page that loads resets it."""
        n = self.strikes[domain] = self.strikes.get(domain, 0) + 1
        pause = min(self.BACKOFF_MAX_S, self.BACKOFF_FIRST_S * 2 ** (n - 1))
        asked = _retry_after_s(retry_after)
        if asked is not None:
            pause = max(self.delay, min(self.BACKOFF_MAX_S, asked))
        self.next_ok[domain] = max(self.next_ok.get(domain, 0), time.time() + pause)
        return pause

    def ok(self, domain: str) -> None:
        self.strikes.pop(domain, None)

    async def acquire(self, domain: str, extra_delay: float | None = None) -> None:
        wait = max(0.0, self.next_ok.get(domain, 0) - time.time())
        if wait:
            await asyncio.sleep(wait)
        self.next_ok[domain] = time.time() + max(self.delay, extra_delay or 0)

    def blocked_domains(self) -> set[str]:
        now = time.time()
        return set(self.busy) | {d for d, t in self.next_ok.items() if t > now + 0.5}


class Rota:
    """Registered crawlers take turns on a fixed number of browsers (a thousand crawlers, a few browsers).
    Each page is credited to the crawler whose turn it is, so every crawler gets the same number of page opens."""

    def __init__(self, specs: list[tuple[str, str, str | None]], refresh=None, every_s: float = 60.0):
        self.specs = specs
        self.i = 0
        # `refresh` returns the current list: crawlers started on chain join, stopped ones leave, without a restart
        self.refresh, self.every_s = refresh, every_s
        self._checked = time.monotonic()

    def next(self) -> tuple[str, str]:
        if self.refresh is not None and time.monotonic() - self._checked >= self.every_s:
            self._checked = time.monotonic()
            try:
                new = self.refresh()
            except Exception:  # noqa: BLE001  a failed refresh keeps the current turns
                log.exception("could not refresh the list of crawlers")
                new = None
            if new:
                self.specs = new
        cid, name, _ = self.specs[self.i % len(self.specs)]
        self.i += 1
        return cid, name


class Crawler:
    def __init__(self, cid: str, name: str, store: Store, pipeline: Pipeline, fetcher: Fetcher,
                 robots: RobotsCache | None, sched: DomainScheduler, settings: Settings,
                 allowed_domains: set[str] | None = None, rota: Rota | None = None):
        self.id, self.name = cid, name
        self.rota = rota
        self.store, self.pipe, self.fetcher, self.robots, self.sched, self.s = store, pipeline, fetcher, robots, sched, settings
        self.allowed_domains = allowed_domains  # None = no domain restriction
        self.pages = 0

    async def _next(self):
        async with self.sched.lock:
            row = self.store.lease_next(self.id, self.sched.blocked_domains())
            if row is not None:
                self.sched.busy.add(row["domain"])
            return row

    async def run(self, stop: asyncio.Event, max_pages: int | None = None) -> None:
        if self.rota is None:
            self.store.set_crawler_status(self.id, "running")
        idle_rounds = 0
        try:
            while not stop.is_set() and (max_pages is None or self.pages < max_pages):
                if self.rota is not None:
                    self.id, self.name = self.rota.next()
                row = await self._next()
                if row is None:
                    idle_rounds += 1
                    if idle_rounds > 20:  # queue empty for ~10 s: this crawler exits
                        break
                    await asyncio.sleep(0.5)
                    continue
                idle_rounds = 0
                try:
                    await self._handle(row)
                finally:
                    self.sched.busy.discard(row["domain"])
        finally:
            if self.rota is None:
                self.store.set_crawler_status(self.id, "idle")

    async def _handle(self, row) -> None:
        url, domain, depth = row["url"], row["domain"], row["depth"]
        if not is_crawlable(url):  # queued before a skip rule was added: drop it without opening it
            self.store.finish(url, "skipped")
            return
        if self.robots and not await self.robots.allowed(url):
            self.store.finish(url, "skipped")
            self.store.log_event(self.id, url, "robots")
            return
        await self.sched.acquire(domain, self.robots.crawl_delay(url) if self.robots else None)
        self.pages += 1
        self.store.set_crawler_current(self.id, url)
        try:
            res = await self.fetcher.fetch(url)
        except Exception as e:
            self.store.finish(url, "failed")
            self.store.log_event(self.id, url, "error", detail=f"fetch: {str(e)[:160]}")
            return
        if res.status in (429, 503):
            pause = self.sched.back_off(domain, res.retry_after)
            # try the page again after the pause, at most 3 times in all
            self.store.finish(url, "queued" if row["attempts"] < 2 else "failed")
            self.store.log_event(self.id, url, "error", detail=f"http {res.status}, site paused {int(pause)} s")
            return
        if res.status >= 400:
            self.store.finish(url, "failed")
            self.store.log_event(self.id, url, "error", detail=f"http {res.status}")
            return
        self.sched.ok(domain)

        out = await self.pipe.process(res, self.id)
        self.store.finish(url, "done")
        title = excerpt = terms = None
        if out.extracted is not None:
            title, excerpt = make_excerpt(out.extracted.title, out.extracted.text)
            terms = matched_terms(excerpt)
        self.store.log_event(self.id, url, out.outcome, out.relevance, out.est_tokens, out.detail,
                             title, excerpt, terms)
        log.info("[%s] %-14s %.2f %s", self.name, out.outcome, out.relevance or 0, url)
        if self.rota is not None:
            self.store.set_crawler_current(self.id, None)  # the turn passes to the next crawler

        # queue links only from relevant pages (branching from off-topic pages wastes requests); seed pages are chosen
        # by hand, so their links are followed even when the page itself is only an index with little text ("thin")
        follow = out.outcome in ("kept", "duplicate", "near_duplicate") or (depth == 0 and out.outcome == "thin")
        if out.extracted and follow and depth < self.s.max_depth:
            rel = out.relevance or 0
            for href in out.extracted.links:
                u = normalize(href, res.url)
                if not u or not is_crawlable(u):
                    continue
                d = domain_of(u)
                if self.allowed_domains is not None and d not in self.allowed_domains:
                    continue
                if self.store.domain_count(d) >= self.s.max_pages_per_domain:
                    continue
                self.store.enqueue(u, d, depth + 1, priority_for(u, depth + 1, rel), url)


def team_cid(name: str) -> str:
    return uuid.uuid5(uuid.NAMESPACE_URL, f"crawler:{name}").hex[:12]


async def run_crawlers(settings: Settings, seeds: list[str], n_crawlers: int, names: list[str] | None = None,
                       owner: str | None = None, max_pages_each: int | None = None, same_domain_only: bool = False,
                       duration_s: float | None = None, include_registered: bool = False,
                       workers: int | None = None) -> dict:
    """n_crawlers team crawlers (named by `names`) plus, optionally, crawlers registered on chain.

    Without `workers` and with no registered crawlers, each crawler uses its own browser.
    Otherwise `workers` browsers are opened and all crawlers take turns using them."""
    from .relevance import LLMJudge, RelevanceFilter

    settings.ensure_dirs()
    store = Store(settings.db_path)
    for s in seeds:
        u = normalize(s)
        if u:
            store.enqueue(u, domain_of(u), 0, 2.0, "seed")
    allowed = {domain_of(normalize(s)) for s in seeds if normalize(s)} if same_domain_only else None

    llm = None
    if settings.llm_base_url and settings.llm_api_key:
        llm = LLMJudge(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    pipe = Pipeline(store, settings, RelevanceFilter(llm, settings.llm_band))
    robots = RobotsCache(settings.user_agent) if settings.respect_robots else None
    sched = DomainScheduler(settings.per_domain_delay_s)
    pool = BrowserPool(settings)
    await pool.start()
    stop = asyncio.Event()
    crawlers: list[Crawler] = []
    specs: list[tuple[str, str, str | None]] = []
    for i in range(n_crawlers):
        name = names[i] if names and i < len(names) else f"crawler-{i + 1:03d}"
        cid = team_cid(name)
        store.upsert_crawler(cid, name, owner)
        specs.append((cid, name, owner))
    team_specs = list(specs)

    def current_specs() -> list[tuple[str, str, str | None]]:
        return team_specs + [(r["id"], r["name"], r["owner"]) for r in store.registered_crawlers()]

    def refresh_specs() -> list[tuple[str, str, str | None]]:
        new = current_specs()
        known = {cid for cid, _, _ in rota.specs}
        for cid, name, _ in new:
            if cid not in known:
                store.set_crawler_status(cid, "running")
                log.info("crawler %s joined the turns", name)
        return new

    if include_registered:
        specs = current_specs()
    rota = None
    if include_registered or workers:
        rota = Rota(specs, refresh_specs if include_registered else None) if specs else None
        # with `workers` set, all browsers are used even when there are fewer crawlers than browsers
        n_workers = max(1, workers) if workers else max(1, min(n_crawlers or 1, len(specs) or 1))
        for cid, _, _ in specs:
            store.set_crawler_status(cid, "running")
    else:
        n_workers = len(specs)
    try:
        for i in range(n_workers if specs else 0):
            cid, name, _ = specs[i % len(specs)]
            fetcher = Fetcher(await pool.new_context(), settings, pool.new_context)
            crawlers.append(Crawler(cid, name, store, pipe, fetcher, robots, sched, settings, allowed, rota))
        tasks = [asyncio.create_task(c.run(stop, max_pages_each)) for c in crawlers]
        if duration_s:
            done, _ = await asyncio.wait(tasks, timeout=duration_s)
            stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if rota is not None:
            for cid, _, _ in rota.specs:
                store.set_crawler_status(cid, "idle")
        for c in crawlers:
            await c.fetcher.close()
        await pool.stop()
        if robots:
            await robots.aclose()
        if llm:
            await llm.aclose()
    stats = store.stats()
    store.close()
    return stats
