"""Builds OKrawl brand assets. Usage: python build_brand.py <output dir> <fontsource space-grotesk files dir>"""
import asyncio, base64, shutil, sys
from pathlib import Path
from playwright.async_api import async_playwright

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
FONTS = Path(sys.argv[2])
INK, WHITE, GREY_D, GREY_L = "#0B0F14", "#FFFFFF", "#8B9096", "#6B7079"
VB = "6 23 108 96"

def bot(body, eye, sw=6, small=False, hl=True):
    if small:
        legs = ('<path d="M 36 56 L 18 44"/><path d="M 36 70 L 14 72"/><path d="M 42 82 L 28 98"/>'
                '<path d="M 84 56 L 102 44"/><path d="M 84 70 L 106 72"/><path d="M 78 82 L 92 98"/>')
        r_body, r_eye = 28, 12
    else:
        legs = ('<path d="M 38 54 L 24 42 L 18 48"/><path d="M 36 66 L 18 64 L 12 72"/><path d="M 40 78 L 28 90 L 30 100"/>'
                '<path d="M 82 54 L 96 42 L 102 48"/><path d="M 84 66 L 102 64 L 108 72"/><path d="M 80 78 L 92 90 L 90 100"/>')
        r_body, r_eye = 25, 11
    pupil = f'<circle cx="64" cy="57" r="4.5" fill="{body}"/>' if hl else ""
    return (f'<g fill="none" stroke="{body}" stroke-width="{sw}" stroke-linecap="round" stroke-linejoin="round">{legs}</g>'
            f'<circle cx="60" cy="64" r="{r_body}" fill="{body}"/><circle cx="60" cy="60" r="{r_eye}" fill="{eye}"/>{pupil}')

def svg(inner, vb=VB, bg=None, title="OKrawl"):
    rect = f'<rect x="{vb.split()[0]}" y="{vb.split()[1]}" width="{vb.split()[2]}" height="{vb.split()[3]}" fill="{bg}"/>' if bg else ""
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{vb}" role="img" aria-label="{title}"><title>{title}</title>{rect}{inner}</svg>'

# --- vector files ---
(OUT/"okrawl-mark-white.svg").write_text(svg(bot(WHITE, INK)))           # for dark backgrounds
(OUT/"okrawl-mark-black.svg").write_text(svg(bot(INK, WHITE)))           # for light backgrounds
fav = svg(f'<rect x="0" y="0" width="120" height="120" rx="26" fill="{INK}"/>' + bot(WHITE, INK, sw=11, small=True, hl=False), vb="0 0 120 120")
(OUT/"favicon.svg").write_text(fav)

f700 = base64.b64encode((FONTS/"space-grotesk-latin-700-normal.woff2").read_bytes()).decode()
f500 = base64.b64encode((FONTS/"space-grotesk-latin-500-normal.woff2").read_bytes()).decode()
CSS = f"""@font-face{{font-family:SG;font-weight:700;src:url(data:font/woff2;base64,{f700}) format('woff2')}}
@font-face{{font-family:SG;font-weight:500;src:url(data:font/woff2;base64,{f500}) format('woff2')}}
*{{margin:0;padding:0;box-sizing:border-box}} html,body{{background:transparent}}
.wm{{font-family:SG;font-weight:700;letter-spacing:-0.02em;line-height:1}}"""

def page(w, h, body, bg="transparent"):
    return f'<!doctype html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body><div id="c" style="width:{w}px;height:{h}px;background:{bg};position:relative;overflow:hidden">{body}</div></body></html>'

def center_mark(size, color_body, color_eye, sw=6, small=False, hl=True):
    return f'<svg viewBox="{VB}" width="{size}" height="{size*96/108:.0f}">{bot(color_body, color_eye, sw, small, hl)}</svg>'

jobs = {
  # token image for the launchpad: square, dark background
  "okrawl-token-1000.png": (1000, 1000, f'<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center">{center_mark(640, WHITE, INK)}</div>', INK),
  # X profile picture: slightly smaller to survive the circular crop
  "okrawl-avatar-400.png": (400, 400, f'<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center">{center_mark(280, WHITE, INK)}</div>', INK),
  # X header 1500x500: the bottom-left corner sits under the profile picture, so content is centre-right
  "okrawl-x-banner-1500x500.png": (1500, 500, f'''
     <div style="position:absolute;left:420px;right:80px;top:0;bottom:0;display:flex;align-items:center;gap:44px">
       {center_mark(210, WHITE, INK)}
       <div style="display:flex;flex-direction:column;gap:22px">
         <div class="wm" style="font-size:116px;color:{GREY_D}"><span style="color:{WHITE}">OK</span>rawl</div>
         <div style="font-family:SG;font-weight:500;font-size:29px;line-height:1.3;color:#C9CDD2;letter-spacing:-0.01em;max-width:700px">Crawled in public. Signed quantum-safe.<br>Trained from scratch.</div>
         <div style="font-family:SG;font-weight:500;font-size:20px;color:{GREY_D};letter-spacing:0.08em">ON X LAYER · OPEN WEIGHTS · OKRAWL.FUN</div>
       </div>
     </div>''', INK),
  # horizontal lockup (transparent background)
  "okrawl-lockup-dark-bg.png": (1600, 400, f'<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;gap:56px">{center_mark(300, WHITE, INK)}<div class="wm" style="font-size:210px;color:{GREY_D}"><span style="color:{WHITE}">OK</span>rawl</div></div>', "transparent"),
  "okrawl-lockup-light-bg.png": (1600, 400, f'<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;gap:56px">{center_mark(300, INK, WHITE)}<div class="wm" style="font-size:210px;color:{GREY_L}"><span style="color:{INK}">OK</span>rawl</div></div>', "transparent"),
  # mark PNG (transparent)
  "okrawl-mark-white-1024.png": (1024, 1024, f'<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center">{center_mark(900, WHITE, INK)}</div>', "transparent"),
  "okrawl-mark-black-1024.png": (1024, 1024, f'<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center">{center_mark(900, INK, WHITE)}</div>', "transparent"),
  # site icons
  "favicon-32.png": (32, 32, f'<div style="position:absolute;inset:0">{fav.replace("<svg ", "<svg width=\"32\" height=\"32\" ")}</div>', "transparent"),
  "apple-touch-icon-180.png": (180, 180, f'<div style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center">{center_mark(132, WHITE, INK, sw=8)}</div>', INK),
}

async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(device_scale_factor=1)
        for name, (w, h, body, bg) in jobs.items():
            await pg.set_viewport_size({"width": w, "height": h})
            await pg.set_content(page(w, h, body, bg))
            await pg.evaluate("document.fonts.ready")
            await pg.locator("#c").screenshot(path=str(OUT/name), omit_background=(bg == "transparent"))
        await b.close()
asyncio.run(main())
print("ok")
