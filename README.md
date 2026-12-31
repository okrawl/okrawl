<p align="center">
  <img src="docs/okrawl-banner.png" alt="OKrawl: Crawled in public. Signed quantum-safe. Trained from scratch." width="100%">
</p>

# OKrawl

**Crawled in public. Signed quantum-safe. Trained from scratch.**

OKrawl is a language model that learns crypto from one source only: the pages its crawlers read on the open web.
The crawlers run in public, every page they keep can be watched live, each day's work is signed with ML-DSA-65 and
recorded on X Layer, and each version of the model is trained from zero and released with open weights.

[okrawl.fun](https://okrawl.fun)

> Live on X Layer mainnet (chain 196).
>
> $OKRAWL: `0x995d04b41e7c5a8ba0c8b19d2201dee936b16e75` · CrawlerRegistry: `0x5bf0C39A88bEcf988DE88cC23Ecd77c40643Ab23` · RewardDistributor: `0xb5323DF0F77Ab616ba794e3be460743257233E78` · ContributionVerifier: `0x05732Dbe81Bc649451E928b414CC0BA4Df9F03f2`

## How it works

```
seed URLs → shared queue → crawlers (headless Chrome) → extract text (HTML + PDF)
   → relevance score ≥ 0.35 → exact dedupe (SHA-256) → near dedupe (MinHash-LSH)
   → SQLite → dataset shards (.jsonl.gz) + manifest (Merkle root)
   → daily epoch: ML-DSA-65 signatures + dataset root + rewards root on X Layer
   → training: tokenizer + OKrawl-N from scratch → Hugging Face
```

| Part | Folder | What it does |
| --- | --- | --- |
| Crawlers and data pipeline | [`crawler/`](crawler) | Real-browser crawling, robots.txt, per-site limits, extraction, relevance scoring, deduplication, dataset export |
| Live site | [`web/`](web) | Network map, live page reader, dataset stats, "Run a crawler" and reward claims |
| Contracts | [`contracts/`](contracts) | `CrawlerRegistry` (burn to start a crawler, post-quantum key hashes), `RewardDistributor` (daily Merkle rewards in OKB) and `ContributionVerifier` (checks each crawler's daily ML-DSA-65 signature with X Layer's built-in verifier) |
| Chain bridge | [`crawler/chain.py`](crawler/chain.py) | Syncs crawlers from chain, signs daily contributions with ML-DSA-65, builds and posts reward trees |
| Training | [`training/`](training) | Tokenizer, Llama-architecture model from scratch, crypto test, Hugging Face export and upload |
| Server setup | [`deploy/`](deploy) | systemd services and timers, Caddy, setup script |

## The model ladder

| Model | Parameters | Training data | Status |
| --- | --- | --- | --- |
| OKrawl-1 | ~42M | 100M tokens | Released: [okrawl/OKrawl-1](https://huggingface.co/okrawl/OKrawl-1) |
| OKrawl-2 | ~125M | 1B tokens | Collecting data |
| OKrawl-3 | ~350M | 4B tokens | Collecting data |
| OKrawl-4 | ~1B | 10B tokens | Collecting data |

Each model card lists the dataset's Merkle root, so anyone can match a model to the exact data it learned from.

## Token

$OKRAWL launches on [Xeno](https://xeno.cash), an X Layer launchpad, paired with OKB. Its launch terms are signed with
ML-DSA and checked by X Layer. Every buy and sell pays a 3% fee that is fixed at launch and can never change: 2% goes to
OKrawl's treasury and 1% to Xeno. Of OKrawl's 2%, 40% goes to crawler owners as daily OKB rewards, shared by the clean
tokens each crawler added that day, and 60% pays for servers, crawling and training. Starting a crawler burns
1,000,000 $OKRAWL.
Details: [`contracts/README.md`](contracts/README.md).

## Run it locally

Python 3.11+ and Node 22+.

```bash
pip install -r requirements.txt
python -m playwright install chromium

# Crawl with 4 crawlers, 200 pages each
python -m crawler -v run --seeds seeds.txt --crawlers 4 --names satoshi,vitalik,hal,nick --max-pages 200

# Serve the live site and API on http://127.0.0.1:8080
python -m crawler serve

# Export a dataset version
python -m crawler export --version v1
```

Contracts:

```bash
cd contracts && npm ci && npx hardhat test
```

Training (needs PyTorch; see [`training/README.md`](training/README.md)):

```bash
pip install -r training/requirements.txt
python -m training prepare --manifest data/shards/v1-manifest.json --out runs/data-v1
python -m training train --config okrawl-1 --data runs/data-v1 --out runs/okrawl-1
```

Tests:

```bash
python -m pytest tests
```

## Documentation

- [`docs/crawler.md`](docs/crawler.md): crawlers, data pipeline, live site and API
- [`deploy/README.md`](deploy/README.md): server setup
- [`contracts/README.md`](contracts/README.md): contracts and token mechanics
- [`training/README.md`](training/README.md): training and publishing models

## Security

Never commit keys. Private keys are read only from environment variables on the server (`/etc/okrawl.env`), and
`.gitignore` blocks env and key files. If you find a vulnerability, send a direct message to [@okrawl](https://x.com/okrawl) on X instead
of opening a public issue.

## License

Code: [MIT](LICENSE). Model weights are released under Apache-2.0 on Hugging Face. Crawled text is not
redistributed; it belongs to the sites it came from.
