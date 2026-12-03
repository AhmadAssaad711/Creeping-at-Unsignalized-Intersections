"""Academic versions of the three attention figures, one image per frame (academic/attn_*.pdf/.png), plus the
attention-over-time graph. Same episodes and frame choices as attention_sequence.py (seed 610002),
critical_sequence.py (seed 610075) and occluded_attention.py (seed 610018); their selection rules are unchanged.
The text that was burnt into the composites goes to academic/attention_captions.txt for the LaTeX captions.

Frame encoding: green sight line and outline, width proportional to the attention weight (weight printed next to cars
with weight >= 0.1); red outline = hidden from the ego; grey block = building; dashed ring = the car of interest.

  python academic_attention.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import academic_style as S
from academic_style import BLUE, ORANGE, INK, MUTED
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import attention_sequence as A
import critical_sequence as CS

CREEP, RUSH = "OCM_creep_s0", "OCM_base_s3"
CAP = []


def draw_clean(st):
    """attention_sequence.draw without the burnt-in text."""
    import cv2
    img = st["frame"].copy(); g = st["geo"]
    for poly in g["rects"]:
        cv2.fillPoly(img, [np.array(poly, np.int32)], (150, 150, 150))
    over = img.copy()
    for vid, fp, c in g["cars"]:
        w = st["att"].get(vid)
        if w is None:
            cv2.polylines(img, [np.array(fp, np.int32)], True, (220, 0, 0), 3, cv2.LINE_AA)
            continue
        cv2.line(over, g["sensor"], c, (0, 160, 0), max(1, int(round(1 + 16 * w))), cv2.LINE_AA)
    img = cv2.addWeighted(over, 0.55, img, 0.45, 0)
    for vid, fp, c in g["cars"]:
        w = st["att"].get(vid)
        if w is not None:
            cv2.polylines(img, [np.array(fp, np.int32)], True, (0, 150, 0), max(1, int(round(1 + 8 * w))), cv2.LINE_AA)
    return img


def frame(st, name, car=None):
    g = st["geo"]; img = draw_clean(st)
    cx, cy = g["centre"]; h, w = img.shape[:2]
    x0, y0 = max(0, cx - 700), max(0, cy - 150)
    crop = img[y0: min(h, cy + 200), x0: min(w, cx + 200)]
    f = plt.figure(figsize=(S.COL, S.COL * crop.shape[0] / crop.shape[1]))
    ax = f.add_axes([0, 0, 1, 1]); ax.imshow(crop); ax.axis("off")
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    for vid, fp, c in g["cars"]:
        wgt = st["att"].get(vid)
        if wgt is not None and wgt >= 0.1:
            ax.text(c[0] - x0 + 14, c[1] - y0 - 14, f"{wgt:.2f}", fontsize=8, color="#006400", path_effects=halo, clip_on=True)
        if car is not None and vid == car:
            ax.add_patch(plt.Circle((c[0] - x0, c[1] - y0), 30, fill=False, ls=(0, (3, 2)), lw=1.0, color=INK))
    ex, ey = g["ego"]
    ax.text(ex - x0, ey - y0 - 22, "ego", fontsize=8, color=BLUE, ha="center", path_effects=halo, clip_on=True)
    S.save(f, name)
    where = f"{-st['s']:.1f} m before" if st["s"] < 0 else f"{st['s']:.1f} m past"
    line = f"{name}: t = {st['t']:.1f} s, v = {st['v']:.1f} m/s, {where} the conflict zone"
    if st["s"] < 0:
        sd = st["v"] ** 2 / 12.0
        line += f", stopping distance {sd:.1f} m ({'can' if sd <= -st['s'] else 'cannot'} stop)"
    if not st.get("final"):
        line += f", visible occluded road {st['vis_m']:.0f} m, braking because it cannot see {max(st['da_vis'], 0):.2f} m/s2"
        line += f", attention on the occluded road {A.o1_att(st):.2f}"
        if car is not None:
            line += f", attention on the marked car {st['att'].get(car, 0.0):.2f}" + ("" if car in st["att"] else " (hidden)")
    CAP.append(line)


def sequence():
    seed = 610002
    steps, ci, oc = A.episode(CREEP, seed, True)
    CAP.append(f"# attention sequence: {CREEP}, seed {seed}, {oc}, commitment step {ci}")
    for k, tag in ((max(0, ci - 10), "a_before"), (ci, "b_commit"), (min(len(steps) - 1, ci + 8), "c_after")):
        frame(steps[k], f"attn_sequence_{tag}")


def critical():
    seed = 610075
    cs, cci, coc = A.episode(CREEP, seed, True)
    i, k = CS.critical_reveal(cs, cci)
    gone = next((j for j in range(i + 1, cci) if k not in cs[j]["o1"]), (i + cci) // 2)
    hold = min(max(gone, i + 1), cci - 1)
    rs, rci, roc = A.episode(RUSH, seed, True)
    rv = next((j for j in range(len(rs) - 1) if any(vis and d <= 30 for d, v, vis in rs[j]["o1"].values())), rci)
    CAP.append(f"# critical reveal: seed {seed}; creeping {CREEP} {coc}; non-creeping {RUSH} {roc}")
    for j, tag in ((i, "a_revealed"), (hold, "b_holding"), (cci, "c_commits")):
        frame(cs[j], f"attn_critical_creeping_{tag}", car=k)
    for j, tag in ((max(0, rv - 5), "a_approach"), (rv, "b_revealed_too_late"), (len(rs) - 1, "c_impact")):
        frame(rs[j], f"attn_critical_noncreeping_{tag}")


def occluded():
    import occluded_attention as OA
    seed = 610018
    rs, rci, roc = A.episode(RUSH, seed, True)
    cs, cci, coc = A.episode(CREEP, seed, True)
    rpid = rs[-2]["near"][2] if rs[-1].get("final") else rs[-1]["near"][2]
    kc = OA.match(cs, rci, rs[rci]["pos"][rpid])
    att_r = np.array([st["att"].get(rpid, np.nan if rpid not in st["pos"] else 0.0) for st in rs if not st.get("final")])
    att_c = np.array([st["att"].get(kc, 0.0) if kc in st["pos"] else np.nan for st in cs if not st.get("final")])
    t_r = np.array([st["t"] for st in rs if not st.get("final")]); t_c = np.array([st["t"] for st in cs if not st.get("final")])
    first_c = next(j for j, st in enumerate(cs) if kc in st["att"])
    peak_c = first_c + int(np.nanargmax(att_c[first_c: cci + 1]))
    first_r = next((j for j, st in enumerate(rs) if rpid in st["att"]), len(rs) - 2)
    CAP.append(f"# occluded car: seed {seed}; creeping {CREEP} {coc}; non-creeping {RUSH} {roc}")
    for j, tag in ((max(0, first_c - 5), "a_hidden"), (peak_c, "b_in_view"), (cci, "c_commits")):
        frame(cs[j], f"attn_occluded_creeping_{tag}", car=kc)
    for j, tag in ((rci, "a_commits_hidden"), (first_r, "b_in_view_too_late"), (len(rs) - 1, "c_impact")):
        frame(rs[j], f"attn_occluded_noncreeping_{tag}", car=rpid)
    f, ax = S.fig(S.COL, 2.4)
    ax.plot(t_c, att_c, color=BLUE, label="creeping")
    ax.plot(t_r, att_r, color=ORANGE, label="non-creeping")
    for t, c in ((cs[cci]["t"], BLUE), (rs[rci]["t"], ORANGE)):
        ax.axvline(t, color=c, lw=0.8, ls=(0, (4, 2)))
    ax.plot([], [], color=MUTED, lw=0.8, ls=(0, (4, 2)), label="commitment")
    ax.set_ylim(-0.03, 1.05); ax.set_xlim(0, max(t_c.max(), t_r.max()))
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Attention on the car that is hit")
    S.top_legend(ax, ncol=3)
    S.save(f, "attn_occluded_attention_vs_time")
    CAP.append(f"attn_occluded_attention_vs_time: creeping commits at t = {cs[cci]['t']:.1f} s, non-creeping at {rs[rci]['t']:.1f} s; "
               f"peak attention before the creeping commitment {np.nanmax(att_c[: cci + 1]):.2f}")


def chain(seed=610018):
    """The mechanism in one episode, both policies, same seed and same hidden car (the occluded-car case): occlusion ->
    braking because the road is hidden -> speed held under the stopping limit -> the car comes into view while the ego can
    still stop -> attention on it -> commitment after it has passed. Four graphs against distance to the conflict zone."""
    import occluded_attention as OA
    rs, rci, roc = A.episode(RUSH, seed, False)
    cs, cci, coc = A.episode(CREEP, seed, False)
    rpid = rs[-1]["near"][2]
    kc = OA.match(cs, rci, rs[rci]["pos"][rpid])
    runs = [("creeping", cs, cci, kc, BLUE), ("non-creeping", rs, rci, rpid, ORANGE)]
    X = (-30, 2)

    def series(steps, key):
        st = [s for s in steps if not s.get("final") and X[0] <= s["s"] <= X[1]]
        return np.array([s["s"] for s in st]), np.array([key(s) for s in st]), st

    def mark(ax, steps, ci, car, key, col):
        """Commitment (black-edged dot) and first step with the car in view (triangle)."""
        if ci is not None and X[0] <= steps[ci]["s"] <= X[1]:
            ax.plot(steps[ci]["s"], key(steps[ci]), "o", ms=5.5, mfc=col, mec=INK, mew=0.8, zorder=6)
        j = next((i for i, s in enumerate(steps) if car in s["att"]), None)
        if j is not None and X[0] <= steps[j]["s"] <= X[1]:
            ax.plot(steps[j]["s"], key(steps[j]), "^", ms=5.5, mfc=col, mec="white", mew=0.6, zorder=6)

    def legend(ax):
        h = [plt.Line2D([], [], color=BLUE, label="creeping"), plt.Line2D([], [], color=ORANGE, label="non-creeping"),
             plt.Line2D([], [], ls="", marker="^", ms=5.5, mfc=MUTED, mec="white", label="car comes into view"),
             plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=MUTED, mec=INK, label="commitment")]
        S.top_legend(ax, h, ncol=2)

    graphs = [("chain_1_visible_road", "Visible occluded road (m)", lambda s: s["vis_m"]),
              ("chain_2_braking_hidden", "Braking because the\nroad is hidden (m/s$^2$)", lambda s: max(s["da_vis"], 0.0)),
              ("chain_3_speed", "Speed (m/s)", lambda s: s["v"]),
              ("chain_4_attention", "Attention on the car", None)]
    for name, ylab, key in graphs:
        f, ax = S.fig(S.COL, 2.3)
        ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        if name == "chain_3_speed":   # point of no return: above v = sqrt(12 d) the ego cannot stop before the zone
            d = np.linspace(0, -X[0], 200)
            ax.fill_between(-d, np.sqrt(12 * d), 12, color="#f6e3dc", lw=0, zorder=0)
            ax.plot(-d, np.sqrt(12 * d), color=INK, lw=0.7)
            ax.text(-24, 10.6, "cannot stop before the zone", fontsize=8, color=INK)
            ax.set_ylim(0, 12)
        for lab, steps, ci, car, col in runs:
            k = key if key is not None else (lambda s, car=car: s["att"].get(car, 0.0))
            x, y, _ = series(steps, k)
            ax.plot(x, y, color=col)
            mark(ax, steps, ci, car, k, col)
        if name == "chain_4_attention":
            ax.set_ylim(-0.03, 1.05)
        ax.set_xlim(*X)
        ax.set_xlabel("Position relative to the conflict-zone entry (m)"); ax.set_ylabel(ylab)
        legend(ax)
        S.save(f, name)
    for lab, steps, ci, car, col in runs:
        j = next((i for i, s in enumerate(steps) if car in s["att"]), None)
        CAP.append(f"chain {lab}: car in view at s = {steps[j]['s']:.1f} m, v = {steps[j]['v']:.1f} m/s "
                   f"(stopping distance {steps[j]['v'] ** 2 / 12:.1f} m); commits at s = {steps[ci]['s']:.1f} m, "
                   f"v = {steps[ci]['v']:.1f} m/s; outcome {'success' if lab == 'creeping' else roc}")


def timelapse_frame(steps, j, car, col, name, trail_steps=15):
    """One intersection frame with the recent past drawn in: fading dots for the ego and the car of interest (every
    0.4 s over the last 3 s), attention lines and weights, the ego's current acceleration as an arrow along its heading
    (dark red = braking, dark grey = accelerating) with its value, speed and the time stamp."""
    st = steps[j]; g = st["geo"]; img = draw_clean(st)
    c0, ex, ey = g["affine"]
    w2p = lambda p: c0 + p[0] * ex + p[1] * ey
    cx, cy = g["centre"]; h, w = img.shape[:2]
    x0, y0 = max(0, cx - 700), max(0, cy - 150)
    crop = img[y0: min(h, cy + 200), x0: min(w, cx + 200)]
    f = plt.figure(figsize=(S.COL, S.COL * crop.shape[0] / crop.shape[1]))
    ax = f.add_axes([0, 0, 1, 1]); ax.imshow(crop); ax.axis("off")
    ax.set_xlim(0, crop.shape[1]); ax.set_ylim(crop.shape[0], 0)
    halo = [pe.withStroke(linewidth=2.4, foreground="white")]
    past = [steps[i] for i in range(max(0, j - trail_steps), j, 2)]
    for n, p in enumerate(past):
        al = 0.15 + 0.6 * (n + 1) / max(len(past), 1)
        q = w2p(p["ego_xy"]) - (x0, y0)
        ax.plot(q[0], q[1], "o", ms=3.2, color=col, alpha=al, mec="none", zorder=4)
        if car in p.get("pos", {}):
            q = w2p(p["pos"][car]) - (x0, y0)
            ax.plot(q[0], q[1], "o", ms=3.2, color="#3a3a3a", alpha=al, mec="none", zorder=4)
    for vid, fp, c in g["cars"]:
        wgt = st["att"].get(vid)
        if wgt is not None and wgt >= 0.1:
            ax.text(c[0] - x0 + 14, c[1] - y0 - 14, f"{wgt:.2f}", fontsize=8, color="#006400", path_effects=halo, clip_on=True)
        if vid == car:
            ax.add_patch(plt.Circle((c[0] - x0, c[1] - y0), 30, fill=False, ls=(0, (3, 2)), lw=1.0, color=INK))
    e = np.array(g["ego"], float) - (x0, y0)
    if not st.get("final"):
        hd = np.array([np.cos(st["ego_heading"]), np.sin(st["ego_heading"])])
        d = (hd[0] * ex + hd[1] * ey); d = d / (np.linalg.norm(d) + 1e-9)
        a = st["a"]; L = 14 * abs(a)
        ac = "#b3261e" if a < 0 else "#3a3a3a"
        if L > 3:
            ax.annotate("", xy=e + np.sign(a) * d * L, xytext=e, arrowprops=dict(arrowstyle="-|>", lw=1.6, color=ac,
                                                                                mutation_scale=9), zorder=7)
        ax.text(e[0] - 26, min(e[1] + 12, crop.shape[0] - 30), f"a = {a:+.1f}".replace("-", "−") + f" m/s$^2$\nv = {st['v']:.1f} m/s",
                fontsize=7.5, color=ac, va="center", ha="right", path_effects=halo, clip_on=True, zorder=7)
    else:   # terminal frame: the collision partner is removed by the simulator, so mark the impact
        ax.plot(e[0], e[1], "X", ms=11, mfc="#b3261e", mec="white", mew=1.0, zorder=8)
        ax.text(e[0], e[1] + 34, "impact", fontsize=8, color="#b3261e", ha="center", path_effects=halo, clip_on=True, zorder=8)
    ax.text(e[0], e[1] - 22, "ego", fontsize=8, color=BLUE, ha="center", path_effects=halo, clip_on=True)
    ax.text(10, 18, f"t = {st['t']:.1f} s", fontsize=8.5, color=INK, va="top", path_effects=halo)
    S.save(f, name)


def timelapse(seed=610018):
    """Six frames, same seed and car: non-creeping a/b/c, creeping a/b/c. a = 1 s before the car comes into view;
    b = the step of the strongest response to the car within 1 s of it coming into view; c = commitment (creeping) or
    impact (non-creeping)."""
    import occluded_attention as OA
    A.episode(RUSH, seed, True)   # warm-up: the first rendered episode in a process can come out black
    rs, rci, roc = A.episode(RUSH, seed, True)
    cs, cci, coc = A.episode(CREEP, seed, True)
    rpid = rs[-2]["near"][2] if rs[-1].get("final") else rs[-1]["near"][2]
    kc = OA.match(cs, rci, rs[rci]["pos"][rpid])
    CAP.append(f"# timelapse seed {seed}: non-creeping {RUSH} {roc}, creeping {CREEP} {coc}")
    for tag, steps, ci, car, col in (("noncreeping", rs, rci, rpid, ORANGE), ("creeping", cs, cci, kc, BLUE)):
        j0 = next(i for i, s in enumerate(steps) if car in s["att"])
        jb = min(range(j0, min(j0 + 6, len(steps) - 1)), key=lambda i: steps[i].get("da_car", {}).get(car, 0.0))
        jc = len(steps) - 1 if tag == "noncreeping" else ci
        for letter, j in (("a", max(0, j0 - 5)), ("b", jb), ("c", jc)):
            timelapse_frame(steps, j, car, col, f"timelapse_{tag}_{letter}")
            s = steps[j]
            CAP.append(f"timelapse_{tag}_{letter}: t = {s['t']:.1f} s, {-s['s']:.1f} m before the zone, v = {s['v']:.1f} m/s, "
                       f"a = {s['a']:+.1f} m/s2, attention on the car {s['att'].get(car, 0.0):.2f}"
                       f"{'' if car in s['att'] else ' (hidden)'}, response to the car {s.get('da_car', {}).get(car, 0.0):+.2f} m/s2, "
                       f"stopping margin {(-s['s'] - s['v'] ** 2 / 12):+.1f} m")


def react(seed=610018):
    """Attention alone is not the difference: both policies attend to the revealed car. What differs is whether they can
    act on it. Same seed and car as the occluded-car case; time measured from the moment the car comes into view.
    Graphs: attention on the car; response to the car (a minus a with that car's token removed; < 0 = brakes for it);
    speed; stopping margin (distance to the conflict zone minus stopping distance v^2/12; < 0 = cannot stop)."""
    import occluded_attention as OA
    rs, rci, roc = A.episode(RUSH, seed, False)
    cs, cci, coc = A.episode(CREEP, seed, False)
    rpid = rs[-1]["near"][2]
    kc = OA.match(cs, rci, rs[rci]["pos"][rpid])
    runs = [("creeping", cs, cci, kc, BLUE, coc), ("non-creeping", rs, rci, rpid, ORANGE, roc)]
    T = (-1.5, 3.5)
    graphs = [("react_1_attention", "Attention on the car", lambda s, c: s["att"].get(c, 0.0)),
              ("react_2_response", "Response to the car (m/s$^2$)", lambda s, c: s.get("da_car", {}).get(c, 0.0)),
              ("react_3_speed", "Speed (m/s)", lambda s, c: s["v"]),
              ("react_4_stopping_margin", "Stopping margin (m)", lambda s, c: -s["s"] - s["v"] ** 2 / 12 if s["s"] < 0 else np.nan)]
    for name, ylab, key in graphs:
        f, ax = S.fig(S.COL, 2.3)
        ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)))
        if name == "react_4_stopping_margin":
            ax.axhspan(-20, 0, color="#f6e3dc", lw=0, zorder=0)
            ax.axhline(0, color=INK, lw=0.7)
            ax.text(T[0] + 0.1, -1.2, "cannot stop before the zone", fontsize=8, color=INK, va="top")
        if name == "react_2_response":
            ax.axhline(0, color=INK, lw=0.5)
        for lab, steps, ci, car, col, oc in runs:
            j0 = next(i for i, s in enumerate(steps) if car in s["att"])
            t0 = steps[j0]["t"]
            st = [s for s in steps if not s.get("final") and T[0] <= s["t"] - t0 <= T[1]]
            x = np.array([s["t"] - t0 for s in st]); y = np.array([key(s, car) for s in st], float)
            ax.plot(x, y, color=col, label=f"{lab} ({oc})")
            if T[0] <= steps[ci]["t"] - t0 <= T[1] and np.isfinite(key(steps[ci], car)):
                ax.plot(steps[ci]["t"] - t0, key(steps[ci], car), "o", ms=5.5, mfc=col, mec=INK, mew=0.8, zorder=6)
            if oc == "collision" and len(x):
                ax.plot(x[-1], y[-1], "X", ms=6, mfc=col, mec=INK, mew=0.6, zorder=6)
        h = [plt.Line2D([], [], color=BLUE, label=f"creeping ({coc})"), plt.Line2D([], [], color=ORANGE, label=f"non-creeping ({roc})"),
             plt.Line2D([], [], ls="", marker="o", ms=5.5, mfc=MUTED, mec=INK, label="commitment"),
             plt.Line2D([], [], ls="", marker="X", ms=6, mfc=MUTED, mec=INK, label="impact")]
        S.top_legend(ax, h, ncol=2)
        if name == "react_1_attention":
            ax.set_ylim(-0.03, 1.05)
        if name == "react_4_stopping_margin":
            ax.set_ylim(-8, 12)
        ax.set_xlim(*T)
        ax.set_xlabel("Time since the car came into view (s)"); ax.set_ylabel(ylab)
        S.save(f, name)
    for lab, steps, ci, car, col, oc in runs:
        j0 = next(i for i, s in enumerate(steps) if car in s["att"])
        win = [s for s in steps[j0: j0 + 10] if not s.get("final")]
        CAP.append(f"react {lab}: in view at t = {steps[j0]['t']:.1f} s, s = {steps[j0]['s']:.1f} m, v = {steps[j0]['v']:.1f} m/s, "
                   f"margin {(-steps[j0]['s'] - steps[j0]['v'] ** 2 / 12):.1f} m; peak attention in 2 s "
                   f"{max(s['att'].get(car, 0) for s in win):.2f}; strongest response to the car in 2 s "
                   f"{min(s.get('da_car', {}).get(car, 0) for s in win):.2f} m/s2; min speed in 2 s {min(s['v'] for s in win):.1f}; "
                   f"commits at t - t_view = {steps[ci]['t'] - steps[j0]['t']:.1f} s; outcome {oc}")


if __name__ == "__main__":
    if "--timelapse" in sys.argv:
        timelapse()
        (S.OUT / "timelapse_captions.txt").write_text("\n".join(CAP), encoding="utf-8")
        print("\n".join(CAP))
        raise SystemExit
    if "--react" in sys.argv:
        react()
        (S.OUT / "react_captions.txt").write_text("\n".join(CAP), encoding="utf-8")
        print("\n".join(CAP))
        raise SystemExit
    if "--chain" in sys.argv:
        chain()
        (S.OUT / "chain_captions.txt").write_text("\n".join(CAP), encoding="utf-8")
        print("\n".join(CAP))
        raise SystemExit
    A.episode(CREEP, 610000, True)   # warm-up: the first rendered episode in a process comes out black
    critical(); occluded(); sequence()
    (S.OUT / "attention_captions.txt").write_text("\n".join(CAP), encoding="utf-8")
    print("\n".join(CAP))
