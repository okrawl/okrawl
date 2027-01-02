"""A crawler, and the orchestrator that coordinates crawlers."""
from __future__ import annotations

import asyncio
import email.utils
import logging
import time
import uuid

from .config import Settings
from .fetcher import BrowserPool, Fetcher, _broken, browser_gone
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


SEED_PRIORITY = 2.0   # start pages from seeds.txt: chosen by hand, so read even on a site past its page limit


def refuses_us(row) -> bool:
    """The site answered almost every page with 401 or 403."""
    return row is not None and row["pages"] >= 20 and row["refused"] >= 0.9 * row["pages"]


def site_limit(row, s: Settings) -> int:
    """How many pages a site may give, from what its pages gave so far (`row` from the sites table, or None).
    Mostly kept: the high limit. Mostly rejected after 100 pages: the low limit. Refusing us (401/403): stop
    (the scheduler tries it again after `REFUSED_RETRY_S`)."""
    if row is None:
        return s.max_pages_per_domain
    pages, kept = row["pages"], row["kept"]
    if refuses_us(row):
        return pages
    if pages >= 50 and (kept >= 0.4 * pages or (pages > s.max_pages_per_domain and kept >= 0.3 * pages)):
        return s.high_max_per_domain
    if pages >= 100 and kept < 0.1 * pages:
        return s.low_max_per_domain
    return s.max_pages_per_domain


class DomainScheduler:
    """Picks the next site and keeps crawlers polite: one crawler per site at a time, a wait between requests to the
    same site, and a longer wait for sites that answered "too many requests".

    Sites take turns: among the sites whose best waiting page has the highest priority (to one decimal), the one
    visited longest ago goes next. So the crawlers spread over many sites at once instead of queueing on the site
    whose links were found first."""

    BACKOFF_FIRST_S = 60.0   # first pause after a site answers "too many requests"; doubles each time
    BACKOFF_MAX_S = 3600.0
    RECOVER_AFTER = 100      # pages loaded in a row before a site's lasting wait is halved
    REFUSED_RETRY_S = 30 * 86400   # a site stopped for answering 401/403 is tried again after 30 days, same rules
    REFRESH_S = 30.0         # how often the list of sites with waiting pages and the site counts are re-read
    EXPLORE_EVERY = 4        # one pick in 4 goes to the site visited longest ago, so new sites still get tried
    NEW_SITE_YIELD = 500     # clean tokens per opened page assumed for a site with fewer than 20 pages opened
                             # (about the average of all sites on 2 Jan 2027)

    def __init__(self, delay_s: float, store: Store | None = None, settings: Settings | None = None):
        self.delay = delay_s
        self.store = store
        self.s = settings or Settings()
        self.busy: set[str] = set()
        self.next_ok: dict[str, float] = {}
        self.strikes: dict[str, int] = {}
        self.lock = asyncio.Lock()
        self.site_delay: dict[str, float] = {}   # lasting wait per site, after "too many requests"
        self.ok_run: dict[str, int] = {}
        self.queued: dict[str, float] = {}       # site -> priority of its best waiting page
        self.last_visit: dict[str, float] = {}
        self.site_rows: dict = {}
        self._refreshed = 0.0
        self._picks = 0
        if store is not None:
            for d, r in store.sites().items():
                if r["delay_s"]:
                    self.site_delay[d] = r["delay_s"]

    # ---- politeness ----
    def min_delay(self, domain: str) -> float:
        slow = max((v for k, v in self.s.slow_sites.items() if domain == k or domain.endswith("." + k)), default=0)
        return max(self.delay, self.site_delay.get(domain, 0), slow)

    def back_off(self, domain: str, retry_after: str | None = None) -> float:
        """The site said "too many requests" (429) or "unavailable" (503): no crawler opens it again until the pause
        is over, so it does not hold a browser. The pause is the site's Retry-After when given, otherwise 1 minute,
        doubling each time up to an hour; a page that loads resets the pause.
        The wait between requests to the site also doubles (up to `max_domain_delay_s`) and stays doubled until
        `RECOVER_AFTER` pages in a row load, so the site is not pushed back into refusing."""
        n = self.strikes[domain] = self.strikes.get(domain, 0) + 1
        pause = min(self.BACKOFF_MAX_S, self.BACKOFF_FIRST_S * 2 ** (n - 1))
        asked = _retry_after_s(retry_after)
        if asked is not None:
            pause = max(self.delay, min(self.BACKOFF_MAX_S, asked))
        self.next_ok[domain] = max(self.next_ok.get(domain, 0), time.time() + pause)
        lasting = min(self.s.max_domain_delay_s, max(2 * self.site_delay.get(domain, self.delay), 2 * self.delay))
        self._set_site_delay(domain, lasting)
        self.ok_run.pop(domain, None)
        return pause

    def ok(self, domain: str) -> None:
        self.strikes.pop(domain, None)
        if domain not in self.site_delay:
            return
        n = self.ok_run[domain] = self.ok_run.get(domain, 0) + 1
        if n >= self.RECOVER_AFTER:
            self.ok_run.pop(domain, None)
            half = self.site_delay[domain] / 2
            self._set_site_delay(domain, half if half > self.delay else None)

    def _set_site_delay(self, domain: str, value: float | None) -> None:
        if value is None:
            self.site_delay.pop(domain, None)
        else:
            self.site_delay[domain] = value
        if self.store is not None:
            self.store.save_site_delay(domain, value)

    async def acquire(self, domain: str, extra_delay: float | None = None) -> None:
        wait = max(0.0, self.next_ok.get(domain, 0) - time.time())
        if wait:
            await asyncio.sleep(wait)
        self.next_ok[domain] = time.time() + max(self.min_delay(domain), extra_delay or 0)

    def blocked_domains(self) -> set[str]:
        now = time.time()
        return set(self.busy) | {d for d, t in self.next_ok.items() if t > now + 0.5}

    # ---- limits ----
    def over_limit(self, domain: str) -> bool:
        row = self.site_rows.get(domain)
        if row is None:
            return False
        if refuses_us(row) and self.store is not None:
            since = row["refused_since"]
            if since is None:
                self.store.mark_refused(domain, time.time())
                self.site_rows[domain] = self.store.site(domain)
            elif time.time() - since >= self.REFUSED_RETRY_S:
                self.store.reset_site(domain)   # counted from zero again: 20 more refusals stop it for 30 more days
                self.site_rows[domain] = row = self.store.site(domain)
        return row["pages"] >= site_limit(row, self.s)

    def note_queued(self, domain: str, priority: float) -> None:
        """A page was added to the queue: its site can be picked without waiting for the next re-read."""
        if priority > self.queued.get(domain, float("-inf")):
            self.queued[domain] = priority

    # ---- picking ----
    def site_yield(self, domain: str) -> float:
        """Clean tokens the site gave per page opened (kept documents only, after the quality rules and dedup),
        rounded to 100 so sites that give about the same take turns. NEW_SITE_YIELD below 20 pages."""
        row = self.site_rows.get(domain)
        if row is None or row["pages"] < 20:
            return self.NEW_SITE_YIELD
        return round(row["kept_tokens"] / row["pages"], -2)

    def _refresh(self, store: Store) -> None:
        store.reclaim_leases()
        self.queued = store.queued_sites()
        self.site_rows = store.sites()
        self._refreshed = time.monotonic()

    async def lease(self, store: Store, crawler_id: str):
        """Lease the next page: the best page of the site whose turn it is. None when no site is ready.

        Among the sites whose best waiting page has the same priority (to one decimal), the site that gave the most
        clean tokens per page opened goes first, then the one visited longest ago. One pick in `EXPLORE_EVERY` ignores the
        kept share, so sites never tried before still get their turn. The wait between requests to one site is
        unchanged: a site that was just visited is not ready again before its delay is over."""
        async with self.lock:
            if not self.queued or time.monotonic() - self._refreshed >= self.REFRESH_S:
                self._refresh(store)
            blocked = self.blocked_domains()
            self._picks += 1
            explore = self._picks % self.EXPLORE_EVERY == 0
            while True:
                best, best_key = None, None
                for d, p in self.queued.items():
                    if d in blocked:
                        continue
                    if explore:
                        key = (round(p, 1), 0.0, -self.last_visit.get(d, 0.0))
                    else:
                        key = (round(p, 1), self.site_yield(d), -self.last_visit.get(d, 0.0))
                    if best_key is None or key > best_key:
                        best, best_key = d, key
                if best is None:
                    return None
                if self.over_limit(best) and self.queued[best] < SEED_PRIORITY:
                    # a site past its limit is read no further, except for start pages added by hand (seeds.txt)
                    del self.queued[best]
                    continue
                row = store.lease_from(best, crawler_id)
                if row is None:
                    del self.queued[best]
                    continue
                if row["priority"] >= SEED_PRIORITY:   # the site's next page may not be a seed: re-read its best
                    nxt = store.best_queued(best)
                    if nxt is None:
                        del self.queued[best]
                    else:
                        self.queued[best] = nxt
                self.busy.add(best)
                self.last_visit[best] = time.time()
                return row


class Rota:
    """Registered crawlers take turns on a fixed number of browsers (a thousand crawlers, a few browsers).
    Each page is credited to the crawler whose turn it is, so every crawler gets the same number of page opens."""

    def __init__(self, specs: list[tuple[str, str, str | None]], refresh=None, every_s: float = 60.0,
                 start_id: str | None = None):
        self.specs = specs
        # a restart continues with the crawler whose turn was next, so the planned restarts favour no one
        self.i = next((k for k, sp in enumerate(specs) if sp[0] == start_id), 0)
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
        # shared by all crawlers of the process: set when the browser is gone, so the process stops and systemd
        # starts it again with a fresh browser instead of failing every page in the queue
        self.health: dict = {"browser_down": False}
        self._stop: asyncio.Event | None = None

    async def _next(self):
        return await self.sched.lease(self.store, self.id)

    async def run(self, stop: asyncio.Event, max_pages: int | None = None) -> None:
        self._stop = stop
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
            if _broken(e):
                # not the page's fault: it goes back to the queue and the site is not counted against
                self.store.finish(url, "queued")
                try:
                    if browser_gone(self.fetcher):
                        raise RuntimeError("browser gone")
                    await self.fetcher.revive()   # only this crawler's context was closed: open a new one
                    self.store.log_event(self.id, url, "error", detail="browser context closed; reopened")
                except Exception:  # noqa: BLE001
                    self.store.log_event(self.id, url, "error", detail="browser stopped; crawler restarting")
                    log.error("the browser is gone (driver out of memory?): stopping so the service restarts")
                    self.health["browser_down"] = True
                    if self._stop is not None:
                        self._stop.set()
                return
            self.store.finish(url, "failed")
            self.store.record_page(domain)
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
            self.store.record_page(domain, refused=res.status in (401, 403))
            self.store.log_event(self.id, url, "error", detail=f"http {res.status}")
            return
        self.sched.ok(domain)

        out = await self.pipe.process(res, self.id)
        self.store.finish(url, "done")
        kept = out.outcome == "kept"
        self.store.record_page(domain, kept=kept, tokens=(out.est_tokens or 0) if kept else 0)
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
        # listing pages (tags, authors, categories) are not kept but lead to the articles, so their links count too
        follow = out.outcome in ("kept", "duplicate", "near_duplicate", "listing") or (depth == 0 and out.outcome == "thin")
        if out.extracted and follow and depth < self.s.max_depth:
            rel = out.relevance or 0
            for href in out.extracted.links:
                u = normalize(href, res.url)
                if not u or not is_crawlable(u):
                    continue
                d = domain_of(u)
                if self.allowed_domains is not None and d not in self.allowed_domains:
                    continue
                if self.sched.over_limit(d):
                    continue
                p = priority_for(u, depth + 1, rel)
                if self.store.enqueue(u, d, depth + 1, p, url):
                    self.sched.note_queued(d, p)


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
            store.enqueue(u, domain_of(u), 0, SEED_PRIORITY, "seed")
    allowed = {domain_of(normalize(s)) for s in seeds if normalize(s)} if same_domain_only else None

    llm = None
    if settings.llm_base_url and settings.llm_api_key:
        llm = LLMJudge(settings.llm_base_url, settings.llm_api_key, settings.llm_model)
    pipe = Pipeline(store, settings, RelevanceFilter(llm, settings.llm_band))
    robots = RobotsCache(settings.user_agent) if settings.respect_robots else None
    sched = DomainScheduler(settings.per_domain_delay_s, store, settings)
    pool = BrowserPool(settings)
    await pool.start()
    stop = asyncio.Event()
    health = {"browser_down": False}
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
        rota = Rota(specs, refresh_specs if include_registered else None,
                    start_id=store.meta_get("rota_next_id")) if specs else None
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
            crawlers[-1].health = health
        tasks = [asyncio.create_task(c.run(stop, max_pages_each)) for c in crawlers]
        if duration_s:
            done, _ = await asyncio.wait(tasks, timeout=duration_s)
            stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if rota is not None:
            if rota.specs:
                store.meta_set("rota_next_id", rota.specs[rota.i % len(rota.specs)][0])
            for cid, _, _ in rota.specs:
                store.set_crawler_status(cid, "idle")
        for c in crawlers:
            await c.fetcher.close()
        await pool.stop()
        if robots:
            await robots.aclose()
        if llm:
            await llm.aclose()
    if health["browser_down"]:
        store.close()
        raise RuntimeError("the browser stopped (Playwright's driver out of memory?); exiting so systemd restarts "
                           "the crawler with a fresh browser")
    stats = store.stats()
    store.close()
    return stats
