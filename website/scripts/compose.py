"""Turn recorded frames into clean website frames: building, hidden cars, attention, a small header, outcome card."""
from __future__ import annotations

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

GREEN, RED, BLUE, GREY = (22, 150, 70), (215, 45, 45), (25, 95, 200), (150, 150, 150)
OUTCOME_COL = {"success": (22, 140, 70), "collision": (200, 40, 40), "timeout": (200, 130, 0)}
CROP = (1000, 760)    # window around the intersection centre (pixels of the 1500 x 800 render)
OUT_W = 720           # output width (height follows the crop aspect)
HEADER = 46


def _font(bold=False, size=18):
    return ImageFont.truetype(font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans",
                                                                                 weight="bold" if bold else "normal")), size)


F_TITLE, F_HUD, F_W, F_OUT = _font(True, 20), _font(False, 16), _font(True, 15), _font(True, 34)


def frame(img, h, title, attention=True, offset=(0, 90)):
    """img: raw render (H, W, 3); h: hud dict from site_episode. Returns the composed frame (uint8)."""
    g = h["geo"]
    base = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(base)
    for poly in g["rects"]:
        d.polygon([tuple(p) for p in poly], fill=GREY)
    if attention:
        over = base.copy(); do = ImageDraw.Draw(over)
        for car in g["cars"]:
            w = h["att"].get(car["id"])
            if w:
                do.line([g["sensor"], car["c"]], fill=GREEN, width=max(1, int(round(1 + 14 * w))))
        base = Image.blend(base, over, 0.6); d = ImageDraw.Draw(base)
    for car in g["cars"]:
        fp = [tuple(p) for p in car["fp"]] + [tuple(car["fp"][0])]
        w = h["att"].get(car["id"])
        if car["hidden"]:
            d.line(fp, fill=RED, width=3)
        elif attention and w:
            d.line(fp, fill=GREEN, width=max(2, int(round(1 + 5 * w))))
            if w >= 0.15:
                d.text((car["c"][0] + 12, car["c"][1] - 22), f"{w:.2f}", font=F_W, fill=(10, 100, 40),
                       stroke_width=3, stroke_fill="white")
    ex, ey = g["ego"]
    d.text((ex - 18, ey - 30), "ego", font=F_W, fill=BLUE, stroke_width=3, stroke_fill="white")
    # crop around the intersection (the camera follows the ego)
    cx, cy = g["centre"][0] + offset[0], g["centre"][1] + offset[1]
    W, H = CROP
    canvas = Image.new("RGB", (W, H), (100, 100, 100))
    canvas.paste(base, (W // 2 - cx, H // 2 - cy))
    out_h = 2 * int(round(OUT_W * H / W / 2))   # even, for yuv420p video
    canvas = canvas.resize((OUT_W, out_h), Image.LANCZOS)
    full = Image.new("RGB", (OUT_W, out_h + HEADER), "white")
    full.paste(canvas, (0, HEADER))
    d = ImageDraw.Draw(full)
    d.text((12, 12), title, font=F_TITLE, fill=(20, 20, 20))
    a = round(h["a"], 1) + 0.0   # no negative zero in the readout
    hud = f"t {h['t']:4.1f} s    v {h['v']:3.1f} m/s    a {'−' if a < 0 else '+'}{abs(a):3.1f} m/s²"
    tw = d.textlength(hud, font=F_HUD)
    d.text((OUT_W - tw - 12, 15), hud, font=F_HUD, fill=(60, 60, 60))
    if h["committed"]:
        tag = "committed"
        d.rounded_rectangle((12, HEADER + 10, 12 + d.textlength(tag, font=F_HUD) + 16, HEADER + 36), 6, fill=BLUE)
        d.text((20, HEADER + 13), tag, font=F_HUD, fill="white")
    return np.asarray(full)


def outcome_card(fr, outcome):
    im = Image.fromarray(fr).convert("RGB")
    d = ImageDraw.Draw(im)
    txt = outcome.upper()
    tw = d.textlength(txt, font=F_OUT)
    W, H = im.size
    x0, y0 = (W - tw) / 2 - 22, H - 78
    d.rounded_rectangle((x0, y0, x0 + tw + 44, y0 + 56), 10, fill=OUTCOME_COL[outcome])
    d.text((x0 + 22, y0 + 8), txt, font=F_OUT, fill="white")
    return np.asarray(im)
