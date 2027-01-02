# Crawlers, data pipeline and live site

OKrawl's crawlers read the crypto web in a real browser and build a clean, deduplicated dataset for a language model
trained from scratch. Each dataset version is fingerprinted by a Merkle root, and each day's root is written to X Layer.

## What it does

```
seed URLs → URL queue → [crawlers 1..N: headless Chromium] → text extraction (HTML + PDF)
   → menus/footers removed → thin-page filter → crypto relevance filter → junk filter → language
   → large pages: repetition check, split into parts → exact copies (SHA-256) → near copies (MinHash)
   → SQLite → training shards (.jsonl.gz) + manifest (Merkle root, contributor list)
```

- **Real browser:** reads documentation sites that are built with JavaScript; skips images, video and fonts.
- **PDF support:** whitepapers are read directly.
- **Relevance filter:** a free lexicon score is applied to every page. Borderline pages can optionally be sent to an
  LLM judge (any OpenAI-compatible API), which keeps API costs low.
- **No branching from off-topic pages:** crawlers do not drift away from crypto and waste requests.
- **Deduplication:** identical or very similar texts are kept once, so the model does not memorise repeats.
- **Quality rules** (`crawler/quality.py`), applied to every page before its text is counted:
  - *Menus, footers and cookie notices* are removed: a line seen on 5 or more earlier pages of the same site goes when
    it sits in a block of 3+ such lines or is a long sentence (disclaimers). Single headings and lines of code, tables
    or numbers stay. Line counts per site are kept in the `site_lines` table.
  - *Listing pages:* tag, author and category pages and page 2, 3, ... of a list (`/tag/`, `/author/`, `/category/`,
    `/page/N`, `?page=N`, or titles like "Topics tagged …", "… Author Archives", "… Archives - Site") are opened and
    their links followed, but the page itself is not kept (`listing`). `/topics/` and `/archive/` are not included:
    on many sites they hold real articles. `python -m crawler unlist [--apply]` takes listing pages kept before the
    rule out of the dataset (to `rejected_documents`; posted days keep their proofs through `rewards/leaves/`).
  - *Data dumps:* a page where more than half of the characters are hex strings, addresses or numbers is dropped
    (`junk`).
  - *Other languages:* a page that is mostly non-Latin script, or where another language's common words outnumber
    the English ones, is stored in `other_language_documents` (`non_english`): not in the English training set and
    not counted for rewards.
  - *Large pages* (over 200,000 tokens): rejected when fewer than half of their 8-word sequences are unique
    (`repetitive`, e.g. a legal archive of the same terms); otherwise split into parts of about 8,000 tokens stored
    as `<url>#part-<n>`. A part whose 8-word sequences are at least half on the same site already (an `llms-full.txt`
    of docs that were crawled page by page) is a copy; the other parts go through the usual copy checks.
  - `python -m crawler reclean <YYYY-MM-DD> [--apply]` applies the same rules to a day's earlier pages, as long as
    the day has no reward file (days posted on chain are never changed; their dataset root is on chain). Pages it
    removes move to `rejected_documents` with the reason; a public record without text goes to
    `<data-dir>/rejected/<day>-quality.json`.
- **Politeness:** respects `robots.txt`, sends one crawler to a site at a time and waits between requests. This is
  both ethical and necessary to avoid being blocked. A site that answers 429 or 503 is paused (its `Retry-After`, or
  1 minute doubling up to an hour) and the page is tried again later, at most 3 times. Its wait between requests
  also doubles (up to `CRAWL_MAX_DOMAIN_DELAY_S`) and stays that way until 100 pages in a row load, then halves
  step by step. Sites known to limit crawlers get a longer wait from the start (`CRAWL_SLOW_SITES`).
- **Sites take turns:** the crawler picks a site first, then that site's best waiting page. Among the sites whose
  best page has the highest priority, the site that gave the most clean tokens per page opened goes first (tokens
  of kept documents only, after the quality rules and dedup), then the one visited longest ago; one pick in four goes to the site visited longest ago whatever its record, so new sites still get
  tried. A site is never picked again before its wait between requests is over.
- **Site limits from what a site gives:** a site may give `CRAWL_MAX_PER_DOMAIN` pages (500). After 50 pages, a
  site whose pages are mostly kept (40% or more) may give `CRAWL_HIGH_MAX_PER_DOMAIN` (20,000); after 100 pages, a
  site whose pages are mostly rejected (under 10% kept) stops at `CRAWL_LOW_MAX_PER_DOMAIN` (200). A site that
  answers almost every page with 401 or 403 is left alone for 30 days, then tried again with the same rules. The
  counts live in the `sites` table. Start pages from `seeds.txt` are read even on a site past its limit (they are
  chosen by hand); the site's other pages still wait.
- **Light pages:** images, video, audio, fonts and subtitles are never downloaded, and requests to known ad,
  analytics, chat-widget and cookie-pop-up hosts are not sent (`CRAWL_BLOCK_TRACKERS=0` turns that off). Each
  browser context is replaced every `CRAWL_RECYCLE_PAGES` pages (50) so memory stays flat.
- **Contribution record:** every document carries the crawler that found it. The manifest lists documents and
  tokens per crawler; rewards are based on this.

## Install

Python 3.11+.

```bash
pip install -r requirements.txt
python -m playwright install chromium     # or: export CRAWL_CHROME_PATH=/usr/bin/google-chrome
```

## Usage

```bash
# 4 crawlers, at most 200 pages each
python -m crawler -v run --seeds seeds.txt --crawlers 4 --names satoshi,vitalik,hal,nick --max-pages 200

# run for 1 hour
python -m crawler run --seeds seeds.txt --crawlers 4 --duration 3600

python -m crawler stats                 # pages, kept documents, tokens, crawlers
python -m crawler sample --n 3          # random sample documents
python -m crawler export --version v1   # data/shards/v1-*.jsonl.gz + v1-manifest.json
```

`--owner 0x...` records the crawler owner's X Layer address. On a live network, owners come from the
`CrawlerRegistry` contract instead (`chain sync`).

## Live site

While the crawlers run, start a second process on the same data folder:

```bash
python -m crawler serve --port 8080          # http://127.0.0.1:8080/
```

- Opens the database **read-only**: it never touches the crawlers, and a crash does not affect crawling.
- The page shows a live network map, the page each crawler is reading, a live feed of every page opened, dataset size,
  progress to the next model and a crawler leaderboard.
- API: `/api/stats`, `/api/events?after=<id>&limit=<n>`, `/api/graph`, `/api/crawlers/<id>`,
  `/api/owner/<address>`, `/api/claims/<address>`, and `/api/stream` for live updates (Server-Sent Events).
- `crawler.html?id=<id>` is each crawler's page: pages read and kept, sites opened, top sources, uptime and rewards.
  Each recently kept page has a Verify link.
- `verify?url=<page>` (okrawl.fun/verify) answers whether a page is in the dataset, from `/api/verify?url=<page>`
  (at most 30 lookups a minute per visitor): kept (which crawler, when, tokens, content hash, the day it counted for),
  kept then removed (and why), read but not kept (why), waiting in the queue, or never read. For a day whose root is
  on X Layer it returns the Merkle path from the page's hash to that root and the crawler's ML-DSA-65 signature for
  the day; the visitor's browser reads the root from RewardDistributor and checks the signature with
  ContributionVerifier's read-only `verifyMLDSA65`. Never the crawled text. The page also lets anyone make an
  ML-DSA-65 key in the browser, sign a message and check it on X Layer the same way (no wallet, no gas).
- Rewards shown on the site are all-time totals in OKB: the sum of every posted day in `<data-dir>/rewards/*.json`
  (a day counts once `crawler chain daily` or `chain post` has put it on chain and written `posted_tx` into the file).
  Claiming does not lower them. With `OKRAWL_REGISTRY` set, files made for another registry (e.g. a testnet
  rehearsal) are ignored, also by `/api/claims/<address>`.
- `/api/pool` returns the latest `Deposited` and `EpochPosted` events of RewardDistributor (transaction hash, block,
  values) and the last block scanned. `crawler chain sync` keeps it up to date when `OKRAWL_DISTRIBUTOR` is set
  (the first run scans from `OKRAWL_START_BLOCK`, 100 blocks per request, a few minutes). `bots.html` uses it for the
  reward timing rows: it reads each transaction back from X Layer before showing it, and hides the rows when the
  chain can't be read. The countdown time and the deposit schedule sentence are meta tags at the top of `bots.html`.
- `/api/activity` feeds the home page's "Rewards, in the open" section: totals (in the pool now, paid to crawlers,
  claimed, still waiting to be claimed, OKRAWL burned) and the latest events of OKrawl's three contracts, newest
  first: crawlers started and stopped, pool deposits, posted reward days, claims, closed days, withdrawals and the
  day's ML-DSA-65 signature checks (grouped into one line per day). `chain sync` records every event in the
  `chain_activity` table (own cursor; the first run scans from `OKRAWL_START_BLOCK`). Each line links to its
  transaction on OKX's explorer; the section stays hidden until the first sync.
- "Today (est.)": `chain sync` also reads the pool (`available()`, capped by `maxPerEpoch()`), and `/api/stats`
  (`estimate`, and `est_today` per crawler) splits it by the clean tokens each registered crawler added since 00:00 UTC,
  with the same formula as the nightly run. It answers what each crawler would get if the day ended now; it is hidden
  when the pool reading is older than 30 minutes and during the first 30 minutes of a UTC day, while the nightly run
  pays the day before. Shown on the leaderboard, the crawler page and `bots.html`.
- If the page cannot reach the API, it runs on sample data with a clear "Demo data" banner, for serverless previews.
- When exposing it to the internet, put Caddy or nginx in front (HTTPS). nginx needs `proxy_buffering off;` for
  `/api/stream`.
- Owner wallet addresses are shown shortened (`0x4b2a…91c0`) and link to the owner's page on OKX's X Layer
  explorer (`web3.okx.com/explorer/x-layer/evm/address/<address>`; transactions `…/evm/tx/<hash>`); the API also
  returns the full address (`owner_address`), which is public on chain anyway. Page text and error details are not
  exposed by the API.
- A community crawler's page has an "On chain" section: owner, its id in CrawlerRegistry, its ML-DSA-65 key hash
  (and whether it is written on chain), and the other crawlers the same wallet started.
- Each paid day in a crawler's "Rewards" list links to the day's posting transaction and, once the owner has claimed
  it, to the claim transaction ("Not claimed yet" until then). `chain sync` records RewardDistributor's `Claimed`
  events (meta key `claims:<distributor>`); a claim is per wallet and day, so it covers every crawler of that wallet.

## Settings (environment variables)

| Variable | Default | Description |
|---|---|---|
| `CRAWL_DATA_DIR` | `data` | Database and outputs |
| `CRAWL_CHROME_PATH` | — | Use the system Chrome |
| `CRAWL_DOMAIN_DELAY_S` | `2.0` | Wait between requests to the same site |
| `CRAWL_MAX_PER_DOMAIN` | `500` | Page limit per site |
| `CRAWL_HIGH_MAX_PER_DOMAIN` | `20000` | Page limit for a site whose pages are mostly kept |
| `CRAWL_LOW_MAX_PER_DOMAIN` | `200` | Page limit for a site whose pages are mostly rejected |
| `CRAWL_MAX_DOMAIN_DELAY_S` | `60` | Longest wait between requests to a site that answered "too many requests" |
| `CRAWL_SLOW_SITES` | `coinmarketcap.com=15,web.archive.org=15` | Sites that get a longer wait from the start |
| `CRAWL_MAX_DEPTH` | `4` | Link depth |
| `CRAWL_RELEVANCE_THRESHOLD` | `0.35` | Pages scoring below this are off-topic |
| `CRAWL_MIN_WORDS` | `80` | Shorter pages are dropped (counted after menus and footers are removed) |
| `CRAWL_RECYCLE_PAGES` | `50` | Replace each browser context after this many pages (0 = never) |
| `CRAWL_BLOCK_TRACKERS` | `1` | Do not load ad, analytics, chat-widget and cookie-pop-up hosts |
| `CRAWL_LLM_BASE_URL` | — | e.g. `https://api.deepseek.com` |
| `CRAWL_LLM_API_KEY` | — | Key for the LLM judge (keep it in the environment only) |
| `CRAWL_LLM_MODEL` | `deepseek-chat` | |
| `CRAWL_USER_AGENT` | `OKrawl/0.1 (...)` | Include your site's address so site owners can identify the crawler |

## Tests

```bash
python -m pytest -q
```

The end-to-end test crawls a local test site with a real Chromium and checks that crypto pages are kept; off-topic,
thin and `robots.txt`-blocked pages are dropped; copies are kept once; PDFs and JavaScript-rendered pages are read;
tracking parameters are removed; and a manifest with a Merkle root is produced.

## How much data each model needs

Rule of thumb: about 2–20 unique tokens per parameter (~20 is the compute-optimal ratio), and at most ~4 passes over
the same text.

| Model | Unique tokens | Approx. pages (~2,500 tokens per page) |
|---|---|---|
| OKrawl-1 (42M) | ~100M | ~40k |
| OKrawl-2 (125M) | ~1B | ~400k |
| OKrawl-3 (350M) | ~4B | ~1.6M |
| OKrawl-4 (1B) | ~10B | ~4M |

## Chain bridge (X Layer)

Starting crawlers (token burn) and daily OKB rewards: [contracts/README.md](../contracts/README.md).

```bash
python -m crawler chain sync        # add crawlers started on chain
python -m crawler chain keys        # create an ML-DSA-65 key per crawler and write its hash on chain
python -m crawler chain daily       # compute and post yesterday's rewards (runs nightly on the server)
python -m crawler chain leaves --day 2027-01-01   # save a posted day's document hashes (done by `daily` itself)
```

Each day's document hashes are saved in `<data-dir>/rewards/leaves/<epoch>.json`, checked against the day's dataset
root first. okrawl.fun/verify builds its proofs from them, so a page stays provable even if a later quality pass
takes documents of that day out of the dataset.

## Known limits

- Token counts are estimates (characters / 4) until the training tokenizer is used for counting.
- When a single site is crawled, politeness rules allow one crawler at a time on it. Crawlers share browsers in turns,
  so each registered crawler gets the same number of page opens.
- SQLite suits a single machine. Spreading crawlers across many machines would need a central coordinator API.
