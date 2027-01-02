"""Page fetching with a real headless Chromium. Also reads pages built with JavaScript (most documentation sites)."""
from __future__ import annotations

from dataclasses import dataclass

from playwright.async_api import Browser, BrowserContext, Error as PWError, async_playwright

from .config import Settings
from .urls import is_pdf_url

# Ad, analytics, chat-widget and consent-pop-up hosts. They add no text, but their scripts cost CPU and keep pages
# from settling. A request to one of these hosts or any of its subdomains is not sent.
TRACKER_HOSTS = frozenset("""
doubleclick.net googlesyndication.com googleadservices.com googletagmanager.com google-analytics.com
googletagservices.com adservice.google.com connect.facebook.net analytics.twitter.com
static.ads-twitter.com ads.linkedin.com snap.licdn.com px.ads.linkedin.com analytics.tiktok.com
hotjar.com hotjar.io clarity.ms segment.com segment.io mixpanel.com amplitude.com heapanalytics.com
fullstory.com mouseflow.com crazyegg.com plausible.io matomo.cloud quantserve.com scorecardresearch.com
newrelic.com nr-data.net sentry.io browser.sentry-cdn.com datadoghq-browser-agent.com
intercom.io intercomcdn.com widget.intercom.io crisp.chat drift.com driftt.com zdassets.com tawk.to
hs-scripts.com hs-analytics.net hsadspixel.net hubspot.com usemessages.com
cookielaw.org onetrust.com cookiebot.com consensu.org usercentrics.eu termly.io
taboola.com outbrain.com criteo.com criteo.net adroll.com adnxs.com rubiconproject.com pubmatic.com
amazon-adsystem.com moatads.com
""".split())


def is_tracker(url: str) -> bool:
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0].lower()
    parts = host.split(".")
    return any(".".join(parts[i:]) in TRACKER_HOSTS for i in range(len(parts) - 1))


@dataclass
class FetchResult:
    url: str            # final URL after redirects
    status: int
    content_type: str
    html: str | None = None
    body: bytes | None = None  # for PDFs
    retry_after: str | None = None  # the site's Retry-After header on 429/503 answers

    @property
    def is_pdf(self) -> bool:
        return "pdf" in self.content_type or (self.body is not None and self.body[:5] == b"%PDF-")


class BrowserPool:
    def __init__(self, settings: Settings):
        self.s = settings
        self._pw = None
        self.browser: Browser | None = None

    async def start(self) -> None:
        self._pw = await async_playwright().start()
        # No GPU on the server: Chromium would draw WebGL/3D pages in software (SwiftShader) and its GPU process
        # used most of the CPU. Only the text is needed, so 3D APIs are off.
        kw = {"headless": True, "args": ["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu",
                                         "--disable-3d-apis", "--disable-webgl"]}
        if self.s.chrome_path:
            kw["executable_path"] = self.s.chrome_path
        self.browser = await self._pw.chromium.launch(**kw)

    async def new_context(self) -> BrowserContext:
        assert self.browser
        ctx = await self.browser.new_context(user_agent=self.s.user_agent, java_script_enabled=True,
                                             accept_downloads=False, viewport={"width": 1280, "height": 900})
        blocked = set(self.s.block_resources)
        trackers = self.s.block_trackers

        async def _route(route):
            req = route.request
            if req.resource_type in blocked or (trackers and req.resource_type != "document" and is_tracker(req.url)):
                await route.abort()
            else:
                await route.continue_()

        await ctx.route("**/*", _route)
        return ctx

    async def stop(self) -> None:
        if self.browser:
            await self.browser.close()
        if self._pw:
            await self._pw.stop()


def _broken(e: Exception) -> bool:
    m = str(e).lower()
    return "crash" in m or "closed" in m


def browser_gone(fetcher: "Fetcher") -> bool:
    """The whole browser is gone, e.g. Playwright's driver ran out of memory: every page would fail from now on."""
    try:
        b = fetcher.ctx.browser
        return b is None or not b.is_connected()
    except Exception:  # noqa: BLE001  (the driver itself is gone)
        return True


class Fetcher:
    """Each crawler gets its own browser context (cookies, cache).

    With `new_context`, the context is replaced by a fresh one every `settings.recycle_pages` pages: a long-lived
    context keeps growing until the service runs out of memory. Only the browser is replaced; which crawler a page is
    credited to and how its text is counted do not depend on it."""

    def __init__(self, ctx: BrowserContext, settings: Settings, new_context=None):
        self.ctx = ctx
        self.s = settings
        self.page = None
        self._crashed = False
        self._new_context = new_context
        self._used = 0  # pages opened with the current context

    async def revive(self) -> None:
        """Replace a closed browser context with a fresh one (raises when the browser itself is gone)."""
        if self._new_context is None:
            raise RuntimeError("no way to open a new browser context")
        fresh = await self._new_context()
        old, self.ctx, self._used = self.ctx, fresh, 0
        self.page = None
        try:
            await old.close()
        except Exception:  # noqa: BLE001  (already closed)
            pass

    async def _recycle_if_due(self) -> None:
        if not self._new_context or self.s.recycle_pages <= 0 or self._used < self.s.recycle_pages:
            return
        fresh = await self._new_context()  # if this fails, the old context stays in use and it is tried again later
        old, self.ctx = self.ctx, fresh
        self._used = 0
        if self.page is not None:
            await self._drop_page()
        try:
            await old.close()
        except Exception:  # noqa: BLE001  (a crashed context is replaced anyway)
            pass

    async def _raw(self, url: str) -> FetchResult:
        r = await self.ctx.request.get(url, timeout=self.s.page_timeout_ms, max_redirects=5)
        body = await r.body()
        if len(body) > self.s.max_page_bytes:
            body = body[: self.s.max_page_bytes]
        return FetchResult(url=r.url, status=r.status, content_type=r.headers.get("content-type", ""), body=body,
                           retry_after=r.headers.get("retry-after"))

    async def fetch(self, url: str) -> FetchResult:
        await self._recycle_if_due()
        self._used += 1
        if is_pdf_url(url):
            return await self._raw(url)
        for attempt in (1, 2):
            if self.page is not None and self._crashed:
                await self._drop_page()
            if self.page is None or self.page.is_closed():
                self.page = await self.ctx.new_page()
                self._crashed = False
                self.page.on("crash", self._on_crash)
            try:
                return await self._fetch_page(url)
            except PWError as e:
                # a crashed or closed tab fails every later page at once: open a fresh tab and try this page once more
                if not _broken(e):
                    raise
                await self._drop_page()
                if attempt == 2:
                    raise

    def _on_crash(self, _page) -> None:
        self._crashed = True

    async def _drop_page(self) -> None:
        page, self.page = self.page, None
        try:
            await page.close()
        except Exception:  # noqa: BLE001  (already crashed or closed)
            pass

    async def _fetch_page(self, url: str) -> FetchResult:
        try:
            resp = await self.page.goto(url, wait_until="domcontentloaded", timeout=self.s.page_timeout_ms)
        except PWError as e:
            # if the browser started a PDF/download, request it directly
            if "Download is starting" in str(e) or "net::ERR_ABORTED" in str(e):
                return await self._raw(url)
            raise
        if resp is None:
            return await self._raw(url)
        ctype = resp.headers.get("content-type", "")
        if "pdf" in ctype:
            return await self._raw(url)
        if resp.status >= 400:  # an error page: nothing to wait for, free the browser at once
            final = self.page.url
            await self._leave()
            return FetchResult(url=final, status=resp.status, content_type=ctype,
                               retry_after=resp.headers.get("retry-after"))
        # give single-page apps a moment to render
        try:
            await self.page.wait_for_load_state("networkidle", timeout=4000)
        except PWError:
            pass
        html = await self.page.content()
        final = self.page.url
        await self._leave()
        return FetchResult(url=final, status=resp.status, content_type=ctype, html=html)

    async def _leave(self) -> None:
        try:  # leave the page: its scripts and animations would keep using CPU until the crawler's next turn
            await self.page.goto("about:blank", timeout=5000)
        except PWError as e:
            if _broken(e):
                await self._drop_page()

    async def close(self) -> None:
        await self.ctx.close()
