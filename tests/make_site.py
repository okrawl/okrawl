"""Builds a fake site for the end-to-end test: crypto pages, off-topic pages, exact and near copies, a thin page,
a JavaScript-rendered page, a PDF whitepaper and robots.txt."""
from __future__ import annotations

import sys
from pathlib import Path

ROLLUP = """X Layer is an Ethereum layer 2 network built on the OP Stack. It uses OKB as the gas token and
produces a block every second. Developers deploy Solidity smart contracts exactly as on Ethereum mainnet,
because the chain is EVM-equivalent. Transactions are batched by the sequencer and posted to Ethereum,
which secures the rollup. Bridges move ERC-20 tokens and OKB between layer 1 and layer 2. Gas fees are low,
which makes on-chain applications such as DeFi protocols, DEX liquidity pools and NFT marketplaces cheaper
to use. Validators and the fault-proof system keep the rollup honest, and the testnet uses chain ID 1952
while mainnet uses chain ID 196. Wallets such as MetaMask connect by adding a custom network.
Post-quantum signature verification with ML-DSA-65 and SLH-DSA is available through precompiles,
so smart contracts can verify quantum-resistant signatures directly on-chain."""

AMM = """An automated market maker (AMM) is a decentralized exchange protocol that prices assets with a
formula instead of an order book. Liquidity providers deposit two tokens into a liquidity pool and earn
fees from every swap. Uniswap popularized the constant product formula x * y = k. Slippage grows with trade
size relative to pool depth, and impermanent loss affects liquidity providers when prices move. Stablecoin
pools such as USDC and USDT pairs use curves that keep slippage low near the peg. Smart contracts hold the
pool reserves, and governance token holders vote on fee switches through the protocol DAO. On-chain oracles
like Chainlink help lending protocols such as Aave value collateral, while MEV searchers watch the mempool."""

COOKING = """A good sourdough bread starts with an active starter. Feed the starter with equal weights of flour
and water and leave it in a warm kitchen until it doubles. Mix the dough with bread flour, water and salt,
then rest it for an hour before folding. Shape the loaf gently, place it in a floured basket and proof it in
the fridge overnight. Bake in a very hot Dutch oven with the lid on for twenty minutes, then remove the lid
so the crust can brown. Let the bread cool completely before slicing so the crumb sets properly. Serve it
with butter, olive oil or a bowl of soup. The same dough also makes excellent pizza and focaccia at home."""

FOOTBALL = """The match ended two to one after a late header in stoppage time. The home side controlled
possession in the first half but struggled to create clear chances against a compact defensive block.
After the break the coach switched to a back three and pushed the full backs higher up the pitch. The
equaliser came from a corner, and the winner followed a long throw that the goalkeeper failed to claim.
Supporters celebrated long after the final whistle, and the result moves the club into the playoff places
with four games left in the season. The captain praised the squad's resilience in the post-match interview."""

HUB = """Welcome to the crypto knowledge hub. This site collects guides about blockchain technology,
from Bitcoin's proof of work and the halving schedule to Ethereum's move to proof of stake. Read about
how a smart contract is compiled to EVM bytecode, why a multisig wallet protects a DAO treasury, and how
a seed phrase derives every private key in a wallet. Our DeFi section covers stablecoin design, yield
farming and governance token voting, and our layer 2 section explains rollups, zero-knowledge proofs and
the zkEVM. New: a guide to tokenomics and bonding curve launches for memecoin creators on Solana."""

STAKING = """Staking secures proof of stake blockchains. Validators lock tokens as collateral and are chosen
to propose and attest to blocks. If a validator signs two conflicting blocks, part of its stake is slashed.
Delegators who do not run a node can delegate to a validator and share the staking rewards, minus a
commission. Liquid staking protocols issue a receipt token that can be used in DeFi while the original
stake keeps earning. Ethereum requires 32 ETH per validator, while Solana and Cosmos chains use delegated
proof of stake with an active validator set. Withdrawal queues limit how fast stake can leave the network."""

NAV ='<nav><a href="/">Home</a> <a href="/docs/rollup.html">Docs</a> <a href="/blog/amm.html">Blog</a></nav>'


def page(title: str, body: str, links: str = "") -> str:
    paras = "".join(f"<p>{p.strip()}</p>" for p in body.split("\n\n"))
    return f"""<!doctype html><html><head><title>{title}</title></head>
<body>{NAV}<main><article><h1>{title}</h1>{paras}{links}</article></main>
<footer>Cookie settings · Privacy · Terms</footer></body></html>"""


def build(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for d in ("docs", "blog", "private", "misc"):
        (root / d).mkdir(exist_ok=True)

    (root / "robots.txt").write_text("User-agent: *\nDisallow: /private/\n")
    (root / "index.html").write_text(page("Crypto knowledge hub", HUB, links="""
        <ul>
          <li><a href="/docs/rollup.html?utm_source=twitter">Rollups explained</a></li>
          <li><a href="/blog/amm.html#section">How AMMs work</a></li>
          <li><a href="/blog/amm-copy.html">AMM mirror</a></li>
          <li><a href="/blog/amm-near.html">AMM syndicated</a></li>
          <li><a href="/misc/sourdough.html">Off topic: bread</a></li>
          <li><a href="/misc/football.html">Off topic: football</a></li>
          <li><a href="/docs/thin.html">Short page</a></li>
          <li><a href="/docs/spa.html">JS rendered docs</a></li>
          <li><a href="/docs/whitepaper.pdf">Whitepaper (PDF)</a></li>
          <li><a href="/private/secret.html">Private</a></li>
          <li><a href="/login">Login</a></li>
          <li><a href="/assets/logo.png">Logo</a></li>
        </ul>"""))
    (root / "docs" / "rollup.html").write_text(page("Rollups on X Layer", ROLLUP.replace("X Layer is", "This guide explains how X Layer works. X Layer is") + "\n\nTokenomics: OKB is used for gas fees and staking incentives on the network."))
    (root / "blog" / "amm.html").write_text(page("How AMMs work", AMM))
    (root / "blog" / "amm-copy.html").write_text(page("How AMMs work (mirror)", AMM))  # birebir kopya metin
    near = AMM.replace("popularized", "made famous").replace("Serve", "Use") + " This article was syndicated from a partner blog."
    (root / "blog" / "amm-near.html").write_text(page("AMMs explained", near))   # near copy
    (root / "misc" / "sourdough.html").write_text(page("Sourdough at home", COOKING, links='<a href="/misc/pizza.html">pizza</a>'))
    (root / "misc" / "pizza.html").write_text(page("Pizza", COOKING))  # link from an off-topic page: must not be queued
    (root / "misc" / "football.html").write_text(page("Late winner", FOOTBALL))
    (root / "docs" / "thin.html").write_text(page("Short", "Ethereum smart contracts. Coming soon."))
    (root / "private" / "secret.html").write_text(page("Secret", ROLLUP))
    # page whose content is built with JavaScript (like most documentation sites)
    js_text = STAKING.replace("\n", " ")
    (root / "docs" / "spa.html").write_text(f"""<!doctype html><html><head><title>Staking docs</title></head>
<body><div id="app">Loading…</div><script>
setTimeout(() => {{ document.getElementById('app').innerHTML =
  '<main><h1>Staking and validators</h1><p>' + {js_text!r} + '</p></main>'; }}, 300);
</script></body></html>""")

    # PDF whitepaper
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(root / "docs" / "whitepaper.pdf"), pagesize=A4)
    c.setTitle("QuantumCrawl Whitepaper")
    text = ("QuantumCrawl whitepaper. A decentralized network of crawlers collects blockchain documentation "
            "and trains an open language model. Each crawler signs its dataset contribution with an ML-DSA-65 "
            "post-quantum signature, and the dataset Merkle root is committed on-chain on X Layer. Token holders "
            "burn tokens to spawn crawlers. Creator fees from token trading fund GPU compute. The smart contracts "
            "are written in Solidity and deployed on the EVM-equivalent layer 2. Rewards are paid in OKB. ")
    for pg in range(2):
        y = 800
        words = (text * 3).split()
        line = ""
        for w in words:
            if len(line) + len(w) > 90:
                c.drawString(40, y, line)
                y -= 14
                line = ""
            line += w + " "
        c.drawString(40, y, line)
        c.showPage()
    c.save()


if __name__ == "__main__":
    build(Path(sys.argv[1] if len(sys.argv) > 1 else "tests/site"))
    print("ok")
