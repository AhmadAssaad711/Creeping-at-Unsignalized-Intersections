"""Explanatory figures for the website: the creeping reward terms against speed, and an annotated scenario diagram.

  python make_figures.py      # writes ../figures/reward_terms.png and ../figures/scenario_layout.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
sys.path.insert(0, str(HERE.parents[1] / "reports" / "publication_figures" / "scripts"))


def reward_terms():
    """Creeping reward per decision step inside the creep zone, as coded in ContinuousRouteConfig/_creep_reward."""
    import academic_style as S
    from creeping.route_continuous import ContinuousRouteConfig
    c = ContinuousRouteConfig()
    lo, hi = c.creep_band_low, c.creep_band_high

    def r(v, conflict):
        out = 0.0
        if lo <= v <= hi:
            out += c.creep_band_bonus
        elif v > hi:
            out -= c.creep_fast_penalty * (v - hi)
        elif not conflict:
            out -= c.creep_idle_penalty * (lo - v)
        if conflict:
            out += c.creep_conflict_bonus if v <= hi else -c.creep_conflict_penalty
        return out

    f, ax = S.fig(S.COL * 1.25, S.H)
    ax.axvspan(lo, hi, color=S.BAND, zorder=0, label="creep band")
    for conflict, col, lab in ((False, S.BLUE, "no vehicle in conflict"), (True, S.ORANGE, f"vehicle in conflict (path TTC < {c.creep_ttc:g} s)")):
        for seg in (np.linspace(0, lo - 1e-6, 50), np.linspace(lo, hi, 50), np.linspace(hi + 1e-6, 10, 80)):
            ax.plot(seg, [r(v, conflict) for v in seg], color=col, lw=1.6, label=lab if seg[0] == 0 else None)
    ax.axhline(0, color=S.MUTED, lw=0.6)
    ax.set_xlabel("Speed inside the creep zone (m/s)")
    ax.set_ylabel("Creeping reward per step")
    ax.set_xlim(0, 10)
    S.top_legend(ax, ncol=1)
    f.savefig(FIG / "reward_terms.png", dpi=300)
    print("saved reward_terms.png")


def scenario_layout(seed=650000):
    """One frame of the POMDP world with the main elements labelled; the ego's route is drawn from the full episode."""
    import compose as C
    import site_episode as E
    from PIL import Image, ImageDraw

    E.run("OCM_creep_s0", seed, True, render=True)          # warm-up (first render in a process is black)
    rec = E.run("OCM_creep_s0", seed, True, render=True)
    img, h = rec["frames"][0]
    g = h["geo"]
    # world -> pixel map of this frame from the building's known corners (x -110..-7, y 7..110)
    (p00, p10, p11, p01) = g["rects"][0]
    sx = (p10[0] - p00[0]) / (-7 - -110)
    sy = (p01[1] - p00[1]) / (110 - 7)
    ox, oy = p00[0] - sx * -110, p00[1] - sy * 7
    pix = lambda x, y: (ox + sx * x, oy + sy * y)
    base = Image.fromarray(img).convert("RGB")
    d = ImageDraw.Draw(base)
    d.polygon([tuple(p) for p in g["rects"][0]], fill=C.GREY)
    # ego route from every frame (camera follows the ego: world = (ego_pix - centre_pix) / scale)
    route = []
    for _, hh in rec["frames"]:
        gg = hh["geo"]
        route.append(pix((gg["ego"][0] - gg["centre"][0]) / sx, (gg["ego"][1] - gg["centre"][1]) / sy))
    d.line(route, fill=(25, 95, 200), width=4)
    # creep zone
    cx, cy = pix(0, 0)
    R = 22 * abs(sx)
    for a0 in range(0, 360, 12):
        d.arc((cx - R, cy - R, cx + R, cy + R), a0, a0 + 7, fill=(25, 95, 200), width=3)
    F = C._font(True, 26)
    labels = [((-62, 28), "building (blocks the view)"), ((-75, -8), "occluded road (priority)"), ((30, -14), "visible road (priority)"),
              ((6, 46), "ego approach"), ((14, 24), "creep zone (22 m)"), ((-30, 14), "ego's left turn")]
    for (x, y), t in labels:
        d.text(pix(x, y), t, font=F, fill="white", stroke_width=4, stroke_fill=(30, 30, 30))
    W, H = 1100, 620
    canvas = Image.new("RGB", (W, H), (100, 100, 100))
    canvas.paste(base, (int(W // 2 - cx), int(H // 2 - cy - 110)))
    canvas.save(FIG / "scenario_layout.png")
    print("saved scenario_layout.png")


if __name__ == "__main__":
    reward_terms()
    scenario_layout()
