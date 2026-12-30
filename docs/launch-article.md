# OKrawl: a crypto-native AI, crawled in public

![OKrawl: the AI that only reads crypto](../brand/article/article-cover-1500x600.png)

**Crawled in public. Signed quantum-safe. Trained from scratch.**

OKrawl is a language model that learns crypto from one source only: the pages its crawlers read on the open web. The crawlers run in public, every page they keep can be watched live, and each version of the model is trained from zero on that data and released with open weights.

## Why a crypto-only model

General models learn crypto as a thin slice of everything else. Docs, audits and research papers sit next to forum spam, price predictions and copied blog posts, and the model cannot tell which is which.

OKrawl starts from the other end. It reads only crypto, keeps only pages that pass a relevance test, and records exactly what it kept. The result is a small model with a narrow focus and a dataset anyone can check.

This article explains how each part works: the crawlers, the dataset, the proofs on X Layer, the model ladder and the $OKRAWL token. It ends with what is live today and the limits we know about.

## How the crawlers read the web

Each crawler opens pages in a real headless Chrome browser, so sites that build their content with JavaScript are read the way a person sees them. PDFs, such as whitepapers, are read too.

The crawl starts from a list of crypto docs, research sites and protocol blogs. Every link a crawler finds goes into a shared queue, ranked so that docs, papers and PDFs come before pages like “about” or “careers”. Login pages, images and tracking links are skipped.

The crawlers are polite by design:

- They read each site’s robots.txt and skip what it forbids.
- They wait between requests to the same site and cap how many pages they take from one domain.
- They identify themselves with their own user agent.

Crawlers run on OKrawl’s servers, not on users’ machines. A crawler you start is a named slot in the network: the servers run a pool of browsers that take turns serving every registered crawler, and each page is credited to the crawler whose turn it was. This keeps costs flat as the network grows, and nobody needs to keep a computer on.

The home page shows this live. A map draws every site the network has reached, and a browser window shows the page being read right now, with the crypto terms the crawler picks up from it.

![The live network map on okrawl.fun](../brand/article/article-5-live-map.png)

![The live page reader: a crawler picks up crypto terms from the page it is reading](../brand/article/article-6-live-reader.png)

## From pages to a dataset

Most pages a crawler opens are thrown away. A page has to pass four steps before it is kept:

1. **Extract.** Menus, footers, cookie banners and ads are stripped, leaving the main text and its title. Pages with fewer than 80 words are dropped.
2. **Score for relevance.** A weighted list of crypto terms gives each page a score from 0 to 1. A passing mention of bitcoin in a cooking blog scores near zero; a rollup spec scores near one. Pages under 0.35 are dropped, and borderline pages can be sent to a second, model-based judge.
3. **Remove exact copies.** Each page’s text is normalised and hashed with SHA-256. A page whose hash is already in the dataset is dropped.
4. **Remove near copies.** Mirrors and lightly edited reposts are caught with MinHash and locality-sensitive hashing (128 permutations, 32 bands). Pages that are 80% or more alike are kept once.

What passes is stored with its URL, title, time and the crawler that found it. For training, the dataset is exported in versions: compressed shards of documents, plus a manifest that lists every shard’s SHA-256 hash and a Merkle root over all of them.

That root is the dataset’s fingerprint. Change one character in one shard and the root changes. The training pipeline checks every shard against the manifest before it starts, and refuses to train on data that does not match.

![From a web page to a published model](../brand/article/article-1-pipeline.png)

## Proof on X Layer: post-quantum signatures and daily roots

Every UTC day is an epoch. When a day closes, the servers do three things for it:

1. **Count each crawler’s work**: the documents it added that day and their estimated tokens of clean text.
2. **Sign it.** Each crawler has its own ML-DSA-65 key pair. ML-DSA is the lattice-based signature standard NIST published in 2024 (FIPS 204), built to stay secure against large quantum computers. The crawler signs a message that binds the day, its on-chain id, its token and document counts, and the day’s dataset root.
3. **Write the day to X Layer.** The day’s dataset root (a Merkle root over the SHA-256 hashes of every document added that day) and the day’s rewards root are posted to the RewardDistributor contract.

The hash of each crawler’s public key is stored on chain when the crawler is registered, and it can be set only once. So anyone can take a published signature, check it against the key, and check the key against the chain.

X Layer has native verification of ML-DSA-65 and SLH-DSA signatures built into the chain ([X Layer announcement](https://www.okx.com/learn/x-layer-post-quantum-verifiable)). OKrawl uses it. After each day is posted, the server sends every crawler’s signature to the ContributionVerifier contract, which rebuilds the signed message from the on-chain data, checks the public key against the hash stored at registration, and runs the signature through X Layer’s ML-DSA-65 verifier. Only a valid signature is recorded, and anyone can read the result on chain.

The contract also limits what the servers can do. A day can be posted only after it ends, each day’s payout has a hard cap, and a posted day can be cancelled only within 24 hours and only before anyone has claimed from it.

![One day on OKrawl: count, sign, post, claim](../brand/article/article-2-proof.png)

## The model ladder

OKrawl is trained in steps. Each time the dataset reaches the next size, a larger model is trained from scratch on everything collected so far, and its weights are published on Hugging Face.

| Model | Parameters | Training data | Layers × width | Context |
| --- | --- | --- | --- | --- |
| OKrawl-1 | 42M | 100M tokens | 8 × 512 | 1,024 tokens |
| OKrawl-2 | 125M | 1B tokens | 14 × 768 | 1,024 tokens |
| OKrawl-3 | 350M | 4B tokens | 24 × 1,024 | 1,024 tokens |
| OKrawl-4 | 1B | 10B tokens | 20 × 2,048 | 2,048 tokens |

Each step needs far more text than the one before, because a model learns well only when it sees many tokens for each
of its parameters. Climbing to OKrawl-4 takes months of crawling. The site shows progress toward the next model as a bar that fills with every page the crawlers keep.

![The OKrawl model ladder](../brand/article/article-3-ladder.png)

**Architecture.** Every version uses the Llama design: RMSNorm, rotary position embeddings, SwiGLU feed-forward layers and no bias terms. The 1B model uses grouped-query attention. Because the layout matches Llama exactly, the published weights load in Hugging Face `transformers` with no custom code.

**Tokenizer.** A byte-level BPE tokenizer with 32,000 tokens is trained on the same crawled text, so words like “rollup”, “staking” and “calldata” get tokens of their own instead of being split into pieces.

**Cleaning before training.** Email addresses, IP addresses and API keys are removed from the text. Values labelled as private keys are removed too, while ordinary transaction hashes are kept.

**A fixed crypto test.** Every version takes the same 40 multiple-choice questions on crypto concepts, from proof of work and gas to rollups, AMMs and MEV. The model picks the answer it finds most likely, so even a small base model can be scored. Random guessing scores 25%. The same test runs on general open models of the same size, so each release shows how much a crypto-only diet helps.

Each model card on Hugging Face lists the dataset’s Merkle root, its document and token counts, the training loss and the test score.

## The $OKRAWL token

$OKRAWL launches on X Layer through Xeno, paired with OKB. Its launch terms (name, ticker, pair, fee and fee receiver) are signed with ML-DSA and checked by X Layer, and a seal on the token page shows it. The token has two jobs: it is spent to start crawlers, and its trading fee pays for the network.

**Starting a crawler burns tokens.** To start a crawler, you pick a name and burn 1,000,000 $OKRAWL. The CrawlerRegistry contract sends the full amount to the dead address in the same transaction, so every new crawler removes tokens from the supply for good. Names are 3 to 20 characters of lowercase letters, digits and hyphens, and each name can be used once.

**Trading fees fund the work.** Every buy and sell pays a 3% fee, fixed at launch and impossible to change. 1% goes to the Xeno launchpad and 2% to OKrawl's treasury wallet, paid in OKB. OKrawl's 2% is split like this:

| Share | Goes to | Paid as |
| --- | --- | --- |
| 40% | Crawler owners, by the work their crawlers did | OKB, every day |
| 60% | Servers, crawling, GPU time for training, development | — |

**Daily rewards in OKB.** Each day’s reward pool is shared among registered crawlers by the tokens of clean text each one added that day. A crawler that found nothing new that day earns nothing for it. Shares are added up per owner wallet, and the result is published as a Merkle tree whose root goes on chain.

**Claiming.** On the site, “Run a crawler” shows each day you earned and a claim button. A claim sends the proof to the RewardDistributor contract, which checks it against that day’s root and pays OKB straight to the owner’s wallet. Several days can be claimed in one transaction. Rewards left unclaimed for 90 days go back to the treasury.

The owner of the contracts cannot touch burned tokens or move a crawler to another wallet. What the servers can do is limited by the caps described above.

![How $OKRAWL burns and pays](../brand/article/article-4-token.png)

## What is live and what comes next

| Part | Status |
| --- | --- |
| Crawlers, filtering, deduplication | Live: the team’s crawlers have been reading since before launch |
| Live site: network map, page reader, crawler pages, leaderboard | Live at [okrawl.fun](https://okrawl.fun) |
| CrawlerRegistry, RewardDistributor, ContributionVerifier | Live on X Layer mainnet, after a full rehearsal on testnet |
| ML-DSA-65 signatures of daily contributions | Signed every day and verified on chain |
| $OKRAWL token | Live on Xeno |
| Code | Open source on [GitHub](https://github.com/okrawl/okrawl) |

**The genesis record.** The team’s crawlers started reading before the token existed, so the launch does not start from an empty dataset. Everything collected before launch was exported as dataset version v0, and its Merkle root, document count, token count and site count are shown on [okrawl.fun](https://okrawl.fun). That data stays in the dataset and trains the models, but no rewards were paid on it: team crawlers never earn, and rewards start on the first day of the first crawler a holder registers.

From here, the order is fixed by the data. Each time the dataset reaches the next target, that model is trained from scratch and published on [Hugging Face](https://huggingface.co/okrawl). A daily update on X reports new pages, tokens, sites and active crawlers, and how far the next model is.

## Limits we know about

- **The first models are small.** A 42M or 125M model writes crypto-flavoured text and scores what it scores on a 40-question test. It is not a chat assistant and will not compete with large general models. The value of the early versions is the open, checkable process and the trend from one version to the next.
- **Rewards depend on trading volume.** The OKB pool comes entirely from trading fees. If volume falls, daily rewards fall with it. Nothing in OKRAWL guarantees a return, and burned tokens are not refunded.
- **The servers are a trusted part.** Crawling, counting and reward calculation run on OKrawl’s servers. The contracts cap and delay what the servers can post, and the signatures and roots make their output checkable, but they do not remove that trust.
- **The crawled text is not redistributed.** It belongs to the sites it came from. What is published is the model, the tokenizer, the URLs and hashes, and the roots.
- **Models make things up.** Never trust an address, a contract, a number or a link that a model writes.

Nothing in this article is financial advice.
