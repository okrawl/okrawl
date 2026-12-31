"""URL normalisation, filtering and prioritisation."""
from __future__ import annotations

import re
from urllib.parse import urldefrag, urljoin, urlparse, urlunparse, parse_qsl, urlencode

# tracking parameters: prevents copies of the same page
_TRACKING = re.compile(r"^(utm_|fbclid|gclid|ref$|ref_src|mc_|igshid|si$)")
_SKIP_EXT = re.compile(
    r"\.(png|jpe?g|gif|webp|svg|ico|mp4|webm|mp3|wav|zip|gz|tar|rar|7z|dmg|exe|apk|css|js|woff2?|ttf|json|xml|rss)$",
    re.I,
)
# login, cart, social sharing, etc.: no data value
_SKIP_PATH = re.compile(r"/(login|signin|signup|register|logout|cart|checkout|account|share|intent|wp-admin|cdn-cgi)(/|$)", re.I)
# share buttons: facebook.com/sharer.php, linkedin.com/shareArticle, pinterest.com/pin/create/button, reddit.com/submit…
_SHARE_PATH = re.compile(r"/(sharer(\.php)?|share\.php|shareArticle|share-offsite|sharing|pin/create|submit|compose/tweet)(/|$)", re.I)
_SHARE_QUERY = re.compile(r"(^|&)share=", re.I)  # WordPress ?share=twitter
# Social networks, video, chat invites, app stores and block explorers: their pages are login walls, players, number
# tables or short posts, so a crawler opening them wastes its turn. A host is skipped when it is one of these or a
# subdomain of one (mobile.twitter.com, m.youtube.com).
_SKIP_HOSTS = frozenset("""
x.com twitter.com t.co facebook.com fb.com fb.me instagram.com threads.net linkedin.com lnkd.in pinterest.com pin.it
reddit.com redd.it tiktok.com snapchat.com tumblr.com vk.com weibo.com bsky.app warpcast.com
youtube.com youtu.be vimeo.com twitch.tv rumble.com spotify.com podcasts.apple.com
t.me telegram.me telegram.org discord.com discord.gg discordapp.com wa.me whatsapp.com
apps.apple.com play.google.com chrome.google.com chromewebstore.google.com addons.mozilla.org
etherscan.io basescan.org arbiscan.io bscscan.com polygonscan.com optimistic.etherscan.io lineascan.build
scrollscan.com blastscan.io ftmscan.com snowtrace.io solscan.io layerzeroscan.com blockchair.com mempool.space
chatgpt.com chat.openai.com claude.ai perplexity.ai grok.com copilot.microsoft.com gemini.google.com chat.deepseek.com
poe.com chat.mistral.ai meta.ai
""".split())
# AI chat prefill and site search links ("ask ChatGPT about this page", google.com/search?q=, dune.com/search?q=):
# they open an empty chat, a login wall or a list of results. Of ~1,200 such pages opened, 9 were kept.
_SEARCH_QUERY = re.compile(r"(^|&)(q|query|prompt|search)=", re.I)
# Paths that are almost always off-topic on an otherwise allowed host (host or its subdomains → path pattern).
# edx.org/learn/*: course catalogue pages, 514 of 554 opened were off-topic.
_SKIP_HOST_PATHS = {"edx.org": re.compile(r"^/learn(/|$)", re.I)}

# high-priority paths: docs, whitepapers, governance, blogs
_BOOST = re.compile(r"(whitepaper|litepaper|docs?|documentation|developer|guide|learn|governance|proposal|eip|bip|research|blog|tokenomics|faq|xlayer|x-layer|okb|onchainos)", re.I)


def normalize(url: str, base: str | None = None) -> str | None:
    if base:
        url = urljoin(base, url)
    url, _ = urldefrag(url.strip())
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        return None
    host = p.hostname.lower() if p.hostname else ""
    if p.port and not ((p.scheme == "http" and p.port == 80) or (p.scheme == "https" and p.port == 443)):
        host = f"{host}:{p.port}"
    path = re.sub(r"/{2,}", "/", p.path or "/")
    query = urlencode([(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not _TRACKING.match(k)])
    return urlunparse((p.scheme, host, path, "", query, ""))


def domain_of(url: str) -> str:
    return urlparse(url).netloc.lower()


def is_skipped_host(host: str) -> bool:
    host = host.lower().split(":")[0]
    parts = host.split(".")
    return any(".".join(parts[i:]) in _SKIP_HOSTS for i in range(len(parts) - 1))


def is_crawlable(url: str) -> bool:
    p = urlparse(url)
    if is_skipped_host(p.netloc):
        return False
    if _SKIP_EXT.search(p.path):
        return False
    if _SKIP_PATH.search(p.path) or _SHARE_PATH.search(p.path) or _SHARE_QUERY.search(p.query):
        return False
    if _SEARCH_QUERY.search(p.query):
        return False
    host = p.netloc.lower().split(":")[0]
    for h, rx in _SKIP_HOST_PATHS.items():
        if (host == h or host.endswith("." + h)) and rx.search(p.path):
            return False
    return len(url) < 2048


def is_pdf_url(url: str) -> bool:
    return urlparse(url).path.lower().endswith(".pdf")


def priority_for(url: str, depth: int, parent_relevance: float) -> float:
    """Higher number = crawled first."""
    score = 1.0 - 0.15 * depth + 0.5 * parent_relevance
    if _BOOST.search(url):
        score += 0.4
    if is_pdf_url(url):
        score += 0.3  # whitepapers are usually PDFs
    return round(score, 4)
