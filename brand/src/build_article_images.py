"""OKrawl article and tweet images. Usage: python build_article_images.py <output dir> <fonts dir> <web dir>"""
import asyncio, base64, functools, http.server, sys, threading
from pathlib import Path
from playwright.async_api import async_playwright

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
FONTS = Path(sys.argv[2]); WEB = Path(sys.argv[3])
BG, INK, G1, G2, G3, LINE = "#000000", "#FFFFFF", "#C9CDD2", "#8B9096", "#5A5F66", "#2A2E33"

def b64(w): return base64.b64encode((FONTS / f"space-grotesk-latin-{w}-normal.woff2").read_bytes()).decode()
CSS = "".join(f"@font-face{{font-family:SG;font-weight:{w};src:url(data:font/woff2;base64,{b64(w)}) format('woff2')}}" for w in (400, 500, 700))
CSS += f"""*{{box-sizing:border-box;margin:0}}body{{background:{BG}}}
#c{{font-family:SG;color:{INK};position:relative;overflow:hidden;background:{BG}}}
.h{{font-weight:700;letter-spacing:-0.025em;line-height:1.02}}
.sub{{font-weight:500;color:{G2};letter-spacing:-0.005em}}
.box{{border:2px solid {LINE};border-radius:14px;padding:26px 26px 24px;background:#07090B}}
.box.on{{border-color:{INK}}}
.bn{{font-weight:700;font-size:30px;letter-spacing:-0.015em}}
.bt{{font-weight:400;font-size:21px;line-height:1.35;color:{G1};margin-top:10px}}
.k{{font-weight:500;font-size:19px;color:{G3};letter-spacing:0.01em}}
.arrow{{color:{G2};font-size:48px;font-weight:400;align-self:center;margin:0 -4px}}
.foot{{position:absolute;left:72px;bottom:44px;display:flex;align-items:center;gap:14px;font-weight:500;font-size:22px;color:{G2}}}
"""

def mark(size, body=INK, eye=BG):
    legs = ('<path d="M 38 54 L 24 42 L 18 48"/><path d="M 36 66 L 18 64 L 12 72"/><path d="M 40 78 L 28 90 L 30 100"/>'
            '<path d="M 82 54 L 96 42 L 102 48"/><path d="M 84 66 L 102 64 L 108 72"/><path d="M 80 78 L 92 90 L 90 100"/>')
    return (f'<svg viewBox="6 23 108 96" width="{size}" height="{size * 96 / 108:.0f}"><g fill="none" stroke="{body}" stroke-width="6" '
            f'stroke-linecap="round" stroke-linejoin="round">{legs}</g><circle cx="60" cy="64" r="25" fill="{body}"/>'
            f'<circle cx="60" cy="60" r="11" fill="{eye}"/><circle cx="64" cy="57" r="4.5" fill="{body}"/></svg>')

def web_bg(op=0.22, cy=300):
    """A faint spider web in the background (the rings of the site's map)."""
    import math
    cx, rings, spokes = 1260, 7, 14
    p = []
    for i in range(1, rings + 1):
        r = 70 * i
        pts = " ".join(f"{cx + r * math.cos(2 * math.pi * k / spokes):.1f},{cy + r * math.sin(2 * math.pi * k / spokes):.1f}" for k in range(spokes))
        p.append(f'<polygon points="{pts}" fill="none" stroke="{G3}" stroke-width="1.2"/>')
    for k in range(spokes):
        a = 2 * math.pi * k / spokes
        p.append(f'<line x1="{cx}" y1="{cy}" x2="{cx + 520 * math.cos(a):.1f}" y2="{cy + 520 * math.sin(a):.1f}" stroke="{G3}" stroke-width="1.2"/>')
    return f'<svg style="position:absolute;inset:0;opacity:{op}" width="1600" height="900">{"".join(p)}</svg>'

FOOT = f'<div class="foot">{mark(34)}<span><span style="color:{INK}">OK</span>rawl</span><span style="color:{G3}">okrawl.fun</span></div>'

def head(title, sub):
    return (f'<div style="position:absolute;left:72px;top:64px;right:72px"><div class="h" style="font-size:50px">{title}</div>'
            f'<div class="sub" style="font-size:26px;margin-top:16px">{sub}</div></div>')

def box(name, text, on=False, w=None, extra=""):
    st = f"width:{w}px;" if w else "flex:1;"
    return f'<div class="box{" on" if on else ""}" style="{st}{extra}"><div class="bn">{name}</div><div class="bt">{text}</div></div>'

A = '<div class="arrow">→</div>'

pipeline = f'''{head("Most pages are thrown away. What stays is checkable.", "From a web page to a published model, every step runs in public.")}
<div style="position:absolute;left:72px;right:72px;top:250px;display:flex;gap:18px">
 {box("Read", "A real headless Chrome opens docs, papers and PDFs. robots.txt respected.")}{A}
 {box("Clean", "Menus, ads and banners stripped. Under 80 words: dropped.")}{A}
 {box("Score", "Crypto relevance 0 to 1. Under 0.35: dropped.")}{A}
 {box("Dedupe", "SHA-256 for exact copies, MinHash for 80% look-alikes.")}
</div>
<div style="position:absolute;left:72px;right:72px;top:540px;display:flex;gap:18px">
 {box("Dataset", "Compressed shards, each hashed. One Merkle root fingerprints the whole set.", True)}{A}
 {box("Train", "OKrawl-N trained from scratch, only after every shard matches the root.")}{A}
 {box("Publish", "Weights, tokenizer and model card with the root, on Hugging Face.")}
</div>{FOOT}'''

proof = f'''{head("Every day is signed post-quantum, then written to X Layer.", "One UTC day = one epoch. The servers can post a day only after it ends.")}
<div style="position:absolute;left:72px;right:72px;top:250px;display:flex;gap:18px">
 {box("1 · Count", "Documents and tokens of clean text each crawler added that day.")}{A}
 {box("2 · Sign", "Each crawler signs its day with its own ML-DSA-65 key (NIST FIPS 204).", True)}{A}
 {box("3 · Post", "Dataset root + rewards root go to the RewardDistributor contract.")}{A}
 {box("4 · Claim", "Owners claim OKB with a Merkle proof, straight to their wallet.")}
</div>
<div style="position:absolute;left:72px;right:72px;top:560px;display:flex;gap:18px">
 {box("Keys on chain", "Each crawler's public key hash is set once, when it registers. It cannot be swapped later.")}
 {box("Limits on the servers", "A hard cap per day. A day can be cancelled only within 24 hours, before any claim.")}
 {box("Mainnet ready", "X Layer verifies ML-DSA-65 natively on mainnet since 23 Dec 2026. On-chain checks come next.")}
</div>{FOOT}'''

bar = lambda pct, label, sub, on=False: (
    f'<div style="display:flex;flex-direction:column;justify-content:flex-end;gap:18px;flex:1">'
    f'<div style="height:{pct}px;border:2px solid {INK if on else LINE};border-radius:14px;background:{INK if on else "#07090B"}"></div>'
    f'<div class="bn">{label}</div><div class="bt" style="margin-top:-12px">{sub}</div></div>')
ladder = f'''{head("Each model is bigger than the last, and only as big as its data.", "Every version is trained from scratch on everything collected so far.")}
<div style="position:absolute;left:72px;right:72px;top:200px;bottom:130px;display:flex;gap:40px;align-items:flex-end">
 {bar(86, "OKrawl-1", "42M parameters<br>after 100M tokens", True)}
 {bar(147, "OKrawl-2", "124M parameters<br>after 1B tokens")}
 {bar(244, "OKrawl-3", "341M parameters<br>after 4B tokens")}
 {bar(420, "OKrawl-4", "1B parameters<br>after 10B tokens")}
</div>{FOOT}
<div class="k" style="position:absolute;right:72px;bottom:50px">Bar height ∝ √ parameters · Llama architecture · open weights</div>'''

token = f'''{head("Starting a crawler burns tokens. Trading fees pay the crawlers.", "Two flows, both on X Layer.")}
<div style="position:absolute;left:72px;top:262px;width:470px">
 <div class="k" style="margin-bottom:16px">START A CRAWLER</div>
 {box("Burn 1,000,000 $OKRAWL", "Pick a name. The full amount goes to the dead address in the same transaction. Gone for good.", True)}
 <div class="bt" style="margin-top:22px;color:{G2}">Names: 3–20 lowercase letters, digits, hyphens. Each name once.</div>
</div>
<div style="position:absolute;left:640px;right:72px;top:262px">
 <div class="k" style="margin-bottom:16px">EVERY BUY AND SELL</div>
 <div style="display:flex;gap:18px;align-items:center">
  {box("3% fee", "2% to OKrawl's treasury, 1% to the Xeno launchpad.", w=250)}{A}
  <div style="flex:1;display:flex;flex-direction:column;gap:18px">
   {box("40% · Crawler owners", "Of OKrawl's 2%. Paid in OKB every day, shared by the clean tokens each crawler added.", True)}
   {box("60% · The network", "Of OKrawl's 2%. Servers, crawling, GPU time for training, development.")}
  </div>
 </div>
</div>{FOOT}'''

cover = f'''{web_bg(0.28)}
<div style="position:absolute;left:96px;top:0;bottom:0;display:flex;flex-direction:column;justify-content:center;gap:28px">
 {mark(150)}
 <div class="h" style="font-size:84px;max-width:900px">The AI that only<br>reads crypto.</div>
 <div class="sub" style="font-size:30px;color:{G1}">Crawled in public. Signed quantum-safe. Trained from scratch.</div>
 <div class="k" style="font-size:22px">ON X LAYER · OPEN WEIGHTS · OKRAWL.FUN</div>
</div>'''

intro_card = f'''{web_bg(0.3, 450)}
<div style="position:absolute;left:96px;top:0;bottom:0;display:flex;flex-direction:column;justify-content:center;gap:30px">
 {mark(170)}
 <div class="h" style="font-size:104px"><span>OK</span><span style="color:{G2}">rawl</span></div>
 <div class="sub" style="font-size:36px;color:{G1};line-height:1.3">Crawled in public.<br>Signed quantum-safe.<br>Trained from scratch.</div>
 <div class="k" style="font-size:24px">A CRYPTO-NATIVE AI ON X LAYER</div>
</div>'''

JOBS = {"article-cover-1500x600.png": (1500, 600, cover), "article-1-pipeline.png": (1600, 900, pipeline),
        "article-2-proof.png": (1600, 900, proof), "article-3-ladder.png": (1600, 900, ladder),
        "article-4-token.png": (1600, 900, token), "tweet-intro-1600x900.png": (1600, 900, intro_card)}


async def main():
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(WEB))
    http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8781), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(device_scale_factor=1)
        for name, (w, hh, body) in JOBS.items():
            await pg.set_viewport_size({"width": w, "height": hh})
            await pg.set_content(f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head>'
                                 f'<body><div id="c" style="width:{w}px;height:{hh}px">{body}</div></body></html>')
            await pg.evaluate("document.fonts.ready")
            await pg.locator("#c").screenshot(path=str(OUT / name))
        # screenshots of the live site (demo data)
        await pg.set_viewport_size({"width": 1600, "height": 900})
        await pg.goto("http://127.0.0.1:8781/index.html")
        await pg.wait_for_timeout(4000)
        await pg.screenshot(path=str(OUT / "article-5-live-map.png"))
        await pg.locator("#reader").scroll_into_view_if_needed()
        await pg.wait_for_timeout(5000)
        await pg.locator("#reader").screenshot(path=str(OUT / "article-6-live-reader.png"))
        await b.close()
    srv.shutdown()

asyncio.run(main())
