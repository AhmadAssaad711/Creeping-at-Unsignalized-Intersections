"""A critical reveal under mutual occlusion: the creeping policy (OCM_creep s0) against a non-creeping policy trained in the
same world (OCM_base s3, the base-reward seed that crosses), same initial traffic.

Selection rule (fixed before searching; first seed from 610000 that meets it):
  creeper: before its point of no return, an o1 car is revealed (visible now, hidden on the previous step) at most 30 m
           and at most 4 s from the conflict zone; afterwards the ego slows below 1.5 m/s within 2.6 s, that car has
           passed the conflict zone when the ego commits, and the episode succeeds.
  rusher:  the same seed ends in a collision with a car from the o1 approach (the nearest car on the last step comes from
           o1 / ir1). Amended 2026-11-28 after the first render: under the original rule (any collision) the selected
           rusher hit an oncoming car that was visible throughout, which does not illustrate occlusion. Rusher policies are
           tried in order OCM_base s3 (trained under mutual occlusion), then NO_base s0 (trained without the building).
Rows: creeper (reveal, holding, commitment); rusher (commitment, first close o1 car in view, impact).

  python critical_sequence.py [--workers 4]
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
CREEP, RUSHERS = "OCM_creep_s0", ("OCM_base_s3", "NO_base_s0")
SEEDS = range(610000, 610300)
if "--seed" in sys.argv:   # re-render a known seed; the selection rule is still checked on it
    SEEDS = [int(sys.argv[sys.argv.index("--seed") + 1])]


def critical_reveal(steps, ci):
    for i in range(1, ci):
        for k, (d, v, vis) in steps[i]["o1"].items():
            if vis and d <= 30 and d / max(v, 0.1) <= 4 and not steps[i - 1]["o1"].get(k, (0, 0, False))[2]:
                return i, k
    return None


def creeper_ok(seed):
    import attention_sequence as A
    steps, ci, oc = A.episode(CREEP, seed, False)
    if oc != "success" or ci is None:
        return None
    r = critical_reveal(steps, ci)
    if r is None:
        return None
    i, k = r
    if min(st["v"] for st in steps[i: i + 14]) >= 1.5 or k in steps[ci]["o1"]:
        return None
    return seed


def nearest_o1(st):
    c = [(d, v) for d, v, vis in st["o1"].values()]
    return min(c) if c else None


if __name__ == "__main__":
    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import attention_sequence as A

    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    with mp.get_context("spawn").Pool(w) as pool:
        cands = [s for s in pool.map(creeper_ok, SEEDS) if s is not None]
    print("creeper candidates:", len(cands), cands[:20], flush=True)
    seed = None
    for RUSH in RUSHERS:
        for s in cands:
            st_, _, oc_ = A.episode(RUSH, s, False)
            if oc_ == "collision" and st_[-1]["near"][0] < 8 and st_[-1]["near"][1] in ("o1", "ir1"):
                seed = s
                break
        print(RUSH, "->", seed, flush=True)
        if seed is not None:
            break
    if seed is None:
        raise SystemExit("no seed meets the rule")
    cs, cci, coc = A.episode(CREEP, seed, True)
    i, k = critical_reveal(cs, cci)
    # holding frame: when the revealed car leaves the approach (enters the conflict zone), strictly between reveal and commitment
    gone = next((j for j in range(i + 1, cci) if k not in cs[j]["o1"]), (i + cci) // 2)
    hold = min(max(gone, i + 1), cci - 1)
    rs, rci, roc = A.episode(RUSH, seed, True)
    rv = next((j for j in range(len(rs) - 1) if any(vis and d <= 30 for d, v, vis in rs[j]["o1"].values())), rci)
    rows = [(CREEP, cs, coc, [(i, "car revealed: it can still stop"), (hold, "holding while the car crosses"),
                              (cci, "commits after the car has passed")]),
            (RUSH, rs, roc, [(max(0, rv - 5), "approaching fast, road still hidden"),
                             (rv, "car revealed: already past the point of no return"), (len(rs) - 1, "impact")])]
    INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.2), facecolor=SURF)
    for r, (name, steps, oc, picks) in enumerate(rows):
        for c, (j, ttl) in enumerate(picks):
            ax = axes[r, c]; st = steps[j]; img = A.draw(st, ttl)
            cx, cy = st["geo"]["centre"]; h, wd = img.shape[:2]
            ax.imshow(img[max(0, cy - 150): min(h, cy + 200), max(0, cx - 700): min(wd, cx + 200)])
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#d8d7d2")
            ax.set_title(f"{'abc'[c]} · {ttl}", loc="left", fontsize=10.5, color=INK)
            n = nearest_o1(st)
            where = f"{-st['s']:.1f} m before" if st["s"] < 0 else f"{st['s']:.1f} m past"
            lines = [f"t = {st['t']:.1f} s,  v = {st['v']:.1f} m/s,  {where} the conflict zone"]
            if st["s"] < 0:
                sd = st["v"] ** 2 / 12.0
                lines.append("stopping distance %.1f m vs %.1f m to the zone: %s"
                             % (sd, -st["s"], "CAN STOP" if sd <= -st["s"] else "CANNOT STOP"))
            if not st.get("final"):
                lines.append(f"visible road behind the building: {st['vis_m']:.0f} m")
                lines.append(f"braking because it cannot see: {max(st['da_vis'], 0):.2f} m/s²")
                lines.append(f"attention on cars still on the o1 approach: {A.o1_att(st):.2f}")
            if n:
                lines.append(f"nearest o1 car still approaching: {n[0]:.0f} m from the zone ({n[0] / max(n[1], 0.1):.1f} s)")
            ax.text(0, -0.03, "\n".join(lines), transform=ax.transAxes, va="top", fontsize=8.8, color=MUTED)
        axes[r, 0].text(-0.04, 0.5, f"{'creeping' if name == CREEP else 'non-creeping'}\n{name}\n({oc})",
                        transform=axes[r, 0].transAxes, rotation=90, va="center", ha="right", fontsize=10, color=INK)
    fig.suptitle(f"The same car revealed to both policies: attention alike, commitment different (mutual occlusion, seed {seed}, same initial traffic)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Green line and outline width = attention weight on that car (weights sum to 1 over visible cars). "
             "Red outline = hidden from the ego. Grey = corner building. o1 = the road behind the building. "
             "'Braking because it cannot see' = acceleration with the building-free visibility input minus the actual acceleration.",
             fontsize=8, color=MUTED)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.91, bottom=0.17, wspace=0.05, hspace=0.62)
    out = A.OUT / "fig_pomdp_critical_reveal.png"
    fig.savefig(out, dpi=150, facecolor=SURF)
    print("seed", seed, "saved", out)
