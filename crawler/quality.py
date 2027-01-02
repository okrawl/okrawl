"""Data quality rules applied to every page before it is counted: boilerplate stripping, a junk check (hex strings,
addresses, numbers), an English check and the large-page rule (repeated content is rejected, real long text is split
into parts that go through the copy checks). Pure functions, so the same rules can be measured on stored pages."""
from __future__ import annotations

import hashlib
import re

MAX_PAGE_TOKENS = 200_000      # a page larger than this is checked for repetition and split into parts
REPEAT_MIN_UNIQUE = 0.5        # below this share of unique 8-word sequences a large page is repeated content
PART_TOKENS = 8_000            # size of the parts a large page is split into
COPY_MIN_OVERLAP = 0.5         # a part whose 8-word sequences are at least this much on the same site is a copy
JUNK_MAX_SHARE = 0.5           # more than half of the characters are hex strings, addresses or numbers
NON_LATIN_MAX_SHARE = 0.2      # share of letters outside the Latin script (Chinese, Russian, Korean, ...)
FOREIGN_MIN_SHARE = 0.03       # another language's common words make up at least this share of the words ...
                               # ... and outnumber the English ones
BOILERPLATE_MIN_PAGES = 5      # a line seen on this many earlier pages of the same site is boilerplate
BOILERPLATE_MAX_CHARS = 200    # longer lines are content, even when they repeat
BOILERPLATE_MIN_RUN = 3        # repeated lines are removed in blocks of at least this many (menus, footers) ...
BOILERPLATE_SENTENCE_WORDS = 8 # ... or alone when they are a sentence this long (disclaimers)

_HEX = re.compile(r"^(0x)?[0-9a-fA-F]{16,}$")
_ADDR0X = re.compile(r"^0x[0-9a-fA-F]{8,}")
_B58 = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{30,}$")
_NUM = re.compile(r"^[\d.,:;%$€£+\-−/()\[\]|#x×*=<>~]+$")
_PUNCT = ".,;:()[]{}\"'`|"
_CODE_CHARS = re.compile(r"[{}\[\]\"\\;=<>`$]")  # a line with these is code or data, never a menu
_COOKIE = re.compile(
    r"\b(we use cookies|this (web)?site uses cookies|accept (all )?cookies|cookie (policy|settings|preferences)"
    r"|manage (your )?(cookie|consent)|reject all|all rights reserved|subscribe to our newsletter"
    r"|sign up for our newsletter|skip to (main )?content)\b", re.I)

STOPWORDS = frozenset("""
the of and to in is that for it as with was on be by this are or from at an not which have has but can
you we they their its will would there been if more also when all one into than these other about what
your our how such may only any so do does most should each who some through after between both while
""".split())


def _is_junk_word(w: str) -> bool:
    w = w.strip(_PUNCT)
    if not w:
        return False
    if _ADDR0X.match(w) or _HEX.match(w):
        return True
    if _B58.match(w) and any(c.isdigit() for c in w) and any(c.isupper() for c in w) and any(c.islower() for c in w):
        return True
    return any(c.isdigit() for c in w) and bool(_NUM.match(w))


# Listing pages (tag, author and category pages, page 2, 3, ... of a list) link to articles but are not articles:
# they are opened and their links followed, but they are not kept. /topics/ and /archive/ are left out on purpose:
# on many sites they hold real articles (e.g. bitcoinops.org/en/topics/).
_LISTING_PATH = re.compile(r"/(tags?|authors?|categor(?:y|ies))/|/page/\d+/?$|[?&]page=\d+(?:&|$)", re.I)
_LISTING_TITLE = re.compile(r"^(topics|posts|articles|stories|news) tagged\b|\bauthor at\b|\bauthor archives\b|"
                            r"\barchives\s*[-|\u2013\u2014:]\s*\S|^latest .{1,60} topics\b", re.I)
LISTING_REASON = "a list of links to other pages (tag, author or category page)"


def is_listing(url: str, title: str | None) -> bool:
    from urllib.parse import urlsplit
    p = urlsplit(url)
    where = p.path + ("?" + p.query if p.query else "")
    return bool(_LISTING_PATH.search(where) or _LISTING_TITLE.search((title or "").strip()))


def junk_share(text: str) -> float:
    """Share of non-space characters that sit in hex strings, 0x addresses, base58 addresses or plain numbers."""
    total = junk = 0
    for w in text.split():
        total += len(w)
        if _is_junk_word(w):
            junk += len(w)
    return junk / total if total else 0.0


# common words of the Latin-script languages seen in the crawl, minus words that are also English
FOREIGN_STOPWORDS = {
    "de": frozenset("der die das und ist nicht mit sich auf für ein eine den dem des von zu werden wird auch oder sind bei".split()),
    "es": frozenset("el la los las que del por para con una es se lo como más pero sus al está son".split()),
    "fr": frozenset("le la les des est une que pour dans qui sur pas avec sont du au ce cette par plus".split()),
    "pt": frozenset("os que não uma para com por são do da dos das em mais como pelo".split()),
    "it": frozenset("il che di della per non sono una gli delle con anche come del questo".split()),
    "nl": frozenset("de het een van en niet zijn voor met op aan ook wordt dat".split()),
    "tr": frozenset("ve bir bu için ile olarak daha çok olan gibi veya ya da kadar".split()),
    "id": frozenset("dan yang di untuk dengan adalah ini itu dari pada tidak akan dalam".split()),
    "pl": frozenset("w nie na się że jest z jak dla oraz".split()),
}


def language_signals(text: str) -> tuple[float, float, float]:
    """(share of English function words, highest share of another language's common words,
    share of letters outside the Latin script)."""
    words = [w.strip(_PUNCT).lower() for w in text.split()]
    words = [w for w in words if w]
    n = len(words) or 1
    en = sum(w in STOPWORDS for w in words) / n
    foreign = max(sum(w in sw for w in words) for sw in FOREIGN_STOPWORDS.values()) / n
    letters = [c for c in text if c.isalpha()]
    non_latin = sum(ord(c) > 0x24F for c in letters) / len(letters) if letters else 0.0
    return en, foreign, non_latin


def is_english(text: str) -> bool:
    """False for pages in another language. Pages with little prose of any language (tables, code, data) count as
    English here; the junk rule deals with them."""
    en, foreign, non_latin = language_signals(text)
    if non_latin > NON_LATIN_MAX_SHARE:
        return False
    return not (foreign >= FOREIGN_MIN_SHARE and foreign > en)


def line_key(line: str) -> int | None:
    """A 63-bit key for a short line (case, spaces and digits ignored), or None for lines that are never boilerplate."""
    s = " ".join(line.split()).lower()
    if not s or len(s) > BOILERPLATE_MAX_CHARS:
        return None
    s = re.sub(r"\d+", "0", s)
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") >> 1


def strip_boilerplate(text: str, seen_on_pages) -> tuple[str, list[int]]:
    """Remove menu, footer and cookie lines. `seen_on_pages(keys) -> {key: n}` says on how many earlier pages of the
    same site each short line appeared. A repeated line is removed only inside a block of at least
    BOILERPLATE_MIN_RUN repeated lines (menus, footers) or when it is a long repeated sentence (disclaimers); a lone
    repeated heading such as "Summary" and lines without letters (code braces, table rules, numbers) are kept.
    Returns the cleaned text and the keys of this page's short lines (each once), which the caller adds to the site's
    counts."""
    lines = text.split("\n")
    keys = [line_key(ln) for ln in lines]
    uniq = sorted({k for k in keys if k is not None})
    counts = seen_on_pages(uniq) if uniq else {}
    rep = [k is not None and counts.get(k, 0) >= BOILERPLATE_MIN_PAGES and any(ch.isalpha() for ch in ln)
           and not _CODE_CHARS.search(ln) for ln, k in zip(lines, keys)]
    drop = [False] * len(lines)
    i = 0
    while i < len(lines):  # blocks of repeated lines; blank lines inside a block do not break it
        if not rep[i]:
            i += 1
            continue
        j, members = i, []
        while j < len(lines) and (rep[j] or not lines[j].strip()):
            if rep[j]:
                members.append(j)
            j += 1
        for m in members:
            if len(members) >= BOILERPLATE_MIN_RUN or len(lines[m].split()) >= BOILERPLATE_SENTENCE_WORDS:
                drop[m] = True
        i = j
    out = [ln for n, ln in enumerate(lines) if not drop[n] and not (len(ln) < 300 and _COOKIE.search(ln))]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()
    return cleaned, uniq


_WORD = re.compile(r"[a-z0-9]+")
SHINGLE_WORDS = 8


def shingles(text: str, step: int = 1) -> set[int]:
    """Hashes of the text's 8-word sequences (lower case, letters and digits only), every `step` words."""
    w = _WORD.findall(text.lower())
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + SHINGLE_WORDS]).encode(), digest_size=8).digest(), "big")
            for i in range(0, max(1, len(w) - SHINGLE_WORDS + 1), step)}


def unique_shingle_share(text: str) -> float:
    """Share of 8-word sequences that occur once or more but are distinct: ~1.0 for real text, low for text that
    repeats itself (the same legal terms pasted a hundred times, a feed of the same posts)."""
    w = _WORD.findall(text.lower())
    n = max(0, len(w) - SHINGLE_WORDS + 1)
    if n <= 0:
        return 1.0
    return len({" ".join(w[i:i + SHINGLE_WORDS]) for i in range(0, n, 4)}) / len(range(0, n, 4))


def overlap_share(text: str, known: set[int]) -> float:
    """Share of the text's 8-word sequences that are in `known`."""
    mine = shingles(text, 4)
    return sum(h in known for h in mine) / len(mine) if mine else 0.0


def split_parts(text: str, part_tokens: int = PART_TOKENS) -> list[str]:
    """Split a long text into parts of about `part_tokens` tokens, at paragraph ends, else at line ends, else
    anywhere (a single endless line)."""
    limit = part_tokens * 4  # same ~4 characters per token as estimate_tokens
    parts, cur, size = [], [], 0
    for block in re.split(r"(\n\n+)", text):
        pieces = [block] if len(block) <= limit else \
            [ln + "\n" for ln in block.split("\n")] if max(map(len, block.split("\n"))) <= limit else \
            [block[i:i + limit] for i in range(0, len(block), limit)]
        for piece in pieces:
            if size + len(piece) > limit and cur:
                parts.append("".join(cur).strip())
                cur, size = [], 0
            cur.append(piece)
            size += len(piece)
    if cur:
        parts.append("".join(cur).strip())
    return [p for p in parts if p]
