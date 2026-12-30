"""Clean text extraction from HTML and PDF."""
from __future__ import annotations

import io
import re
import unicodedata
from dataclasses import dataclass

from bs4 import BeautifulSoup

try:
    import trafilatura
except ImportError:  # falls back to BeautifulSoup without trafilatura
    trafilatura = None


@dataclass
class Extracted:
    title: str
    text: str
    links: list[str]
    kind: str  # html | pdf

    @property
    def words(self) -> int:
        return len(self.text.split())


_WS = re.compile(r"[ \t\u00a0]+")
_BLANKS = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = "".join(ch for ch in text if ch in "\n\t" or unicodedata.category(ch)[0] != "C")
    lines = [_WS.sub(" ", ln).strip() for ln in text.splitlines()]
    # drop short repeated lines such as menus and cookie banners
    out, seen_short = [], set()
    for ln in lines:
        if len(ln) < 40:
            key = ln.lower()
            if key in seen_short:
                continue
            seen_short.add(key)
        out.append(ln)
    return _BLANKS.sub("\n\n", "\n".join(out)).strip()


def extract_html(html: str, url: str) -> Extracted:
    soup = BeautifulSoup(html, "lxml")
    title = (soup.title.string or "").strip() if soup.title and soup.title.string else ""
    links = [a.get("href") for a in soup.find_all("a", href=True)]

    text = ""
    if trafilatura is not None:
        text = trafilatura.extract(
            html, url=url, include_comments=False, include_tables=True,
            favor_recall=True, deduplicate=True,
        ) or ""
    if len(text.split()) < 50:  # fallback when trafilatura finds little (e.g. documentation sites)
        for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg", "iframe"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.body or soup
        alt = main.get_text("\n")
        if len(alt.split()) > len(text.split()):
            text = alt
    return Extracted(title=title, text=clean_text(text), links=links, kind="html")


def extract_pdf(data: bytes, max_pages: int = 300) -> Extracted:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    parts = []
    for i, page in enumerate(reader.pages):
        if i >= max_pages:
            break
        try:
            parts.append(page.extract_text() or "")
        except Exception:
            continue
    title = ""
    try:
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title)
    except Exception:
        pass
    text = "\n\n".join(parts)
    # join words split at line ends in PDFs: "block-\nchain" -> "blockchain"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return Extracted(title=title, text=clean_text(text), links=[], kind="pdf")


def estimate_tokens(text: str) -> int:
    """Rough estimate until the training tokenizer is used: ~4 characters per token (typical for BPE)."""
    return max(1, len(text) // 4)
