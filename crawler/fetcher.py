"""Page fetching with a real headless Chromium. Also reads pages built with JavaScript (most documentation sites)."""
from __future__ import annotations

from dataclasses import dataclass

from playwright.async_api import Browser, BrowserContext, Error as PWError, async_playwright

from .config import Settings
from .urls import is_pdf_url


@dataclass
class FetchResult:
    url: str            # final URL after redirects
    status: int
    content_type: str
    html: str | None = None
    body: bytes | None = None  # for PDFs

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

        async def _route(route):
            if route.request.resource_type in blocked:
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


class Fetcher:
    """Each crawler gets its own browser context (cookies, cache)."""

    def __init__(self, ctx: BrowserContext, settings: Settings):
        self.ctx = ctx
        self.s = settings
        self.page = None
        self._crashed = False

    async def _raw(self, url: str) -> FetchResult:
        r = await self.ctx.request.get(url, timeout=self.s.page_timeout_ms, max_redirects=5)
        body = await r.body()
        if len(body) > self.s.max_page_bytes:
            body = body[: self.s.max_page_bytes]
        return FetchResult(url=r.url, status=r.status, content_type=r.headers.get("content-type", ""), body=body)

    async def fetch(self, url: str) -> FetchResult:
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
        # give single-page apps a moment to render
        try:
            await self.page.wait_for_load_state("networkidle", timeout=4000)
        except PWError:
            pass
        html = await self.page.content()
        final = self.page.url
        try:  # leave the page: its scripts and animations would keep using CPU until the crawler's next turn
            await self.page.goto("about:blank", timeout=5000)
        except PWError as e:
            if _broken(e):
                await self._drop_page()
        return FetchResult(url=final, status=resp.status, content_type=ctype, html=html)

    async def close(self) -> None:
        await self.ctx.close()
