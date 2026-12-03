"""A crash into a car that received no attention before the point of no return, against the creeping policy attending to
the same car as it inches forward (mutual occlusion, same seed, same initial traffic).

Selection rule (fixed before searching, seeds 610000-610299, first seed that meets it):
  non-creeping (OCM_base s3, then NO_base s0 if none): the episode ends in a collision with a car from the o1 approach
    (nearest car on the last step, < 8 m, lane from o1 / ir1), and that car was hidden from the ego at the non-creeping
    policy's commitment step (so its attention on it before the point of no return is 0 by construction).
  creeping (OCM_creep s0): same seed succeeds; the same car (matched by position, within 1.5 m, at the non-creeping
    commitment time; a hidden car does not react to the ego, so its trajectory is the same in both runs until it sees
    the ego) becomes visible before the creeping commitment and gets attention >= 0.3 at some step before it.
Figure: frames for both policies plus the attention on that car against time, with each policy's commitment marked.

  python occluded_attention.py [--workers 4] [--seed S]
"""
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
CREEP, RUSHERS = "OCM_creep_s0", ("OCM_base_s3", "NO_base_s0")
SEEDS = range(610000, 610300)
if "--seed" in sys.argv:
    SEEDS = [int(sys.argv[sys.argv.index("--seed") + 1])]


def rusher_case(args):
    """(seed, partner position at the rusher commitment, commit index) if the non-creeping run qualifies."""
    import attention_sequence as A
    name, seed = args
    steps, ci, oc = A.episode(name, seed, False)
    last = steps[-1]
    if oc != "collision" or ci is None or not (last["near"][0] < 8 and last["near"][1] in ("o1", "ir1")):
        return None
    pid = last["near"][2]
    if pid in steps[ci]["att"]:          # visible at commitment: not this case
        return None
    if pid not in steps[ci]["pos"]:
        return None
    return seed, steps[ci]["pos"][pid], ci


def match(steps, idx, p, tol=1.5):
    if idx >= len(steps):
        return None
    best = min(((np.hypot(q[0] - p[0], q[1] - p[1]), k) for k, q in steps[idx]["pos"].items()), default=(np.inf, None))
    return best[1] if best[0] <= tol else None


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import attention_sequence as A

    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    found = None
    for RUSH in RUSHERS:
        with mp.get_context("spawn").Pool(w) as pool:
            cands = [c for c in pool.map(rusher_case, [(RUSH, s) for s in SEEDS]) if c is not None]
        print(RUSH, "non-creeping candidates:", len(cands), [c[0] for c in cands][:20], flush=True)
        for seed, p, rci0 in cands:
            cs, cci, coc = A.episode(CREEP, seed, False)
            if coc != "success" or cci is None:
                continue
            k = match(cs, rci0, p)
            if k is None:
                continue
            pre = [st["att"].get(k, 0.0) for st in cs[:cci + 1]]
            if max(pre) >= 0.3:
                found = (RUSH, seed)
                break
        print(RUSH, "->", found, flush=True)
        if found:
            break
    if not found:
        raise SystemExit("no seed meets the rule")
    RUSH, seed = found
    rs, rci, roc = A.episode(RUSH, seed, True)
    cs, cci, coc = A.episode(CREEP, seed, True)
    rpid = rs[-2]["near"][2] if rs[-1].get("final") else rs[-1]["near"][2]
    kc = match(cs, rci, rs[rci]["pos"][rpid])
    att_r = np.array([st["att"].get(rpid, np.nan if rpid not in st["pos"] else 0.0) for st in rs if not st.get("final")])
    att_c = np.array([st["att"].get(kc, 0.0) if kc in st["pos"] else np.nan for st in cs if not st.get("final")])
    t_r = np.array([st["t"] for st in rs if not st.get("final")]); t_c = np.array([st["t"] for st in cs if not st.get("final")])
    first_c = next(j for j, st in enumerate(cs) if kc in st["att"])
    peak_c = first_c + int(np.nanargmax(att_c[first_c: cci + 1]))
    first_r = next((j for j, st in enumerate(rs) if rpid in st["att"]), len(rs) - 2)

    INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    fig = plt.figure(figsize=(19, 9.6), facecolor=SURF)
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 0.85], left=0.04, right=0.965, top=0.9, bottom=0.12, wspace=0.12, hspace=0.6)

    def frame(ax, st, ttl, car):
        img = A.draw(st, ttl)
        cx, cy = st["geo"]["centre"]; h, wd = img.shape[:2]
        ax.imshow(img[max(0, cy - 150): min(h, cy + 200), max(0, cx - 700): min(wd, cx + 200)])
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#d8d7d2")
        ax.set_title(ttl, loc="left", fontsize=10.5, color=INK)
        where = f"{-st['s']:.1f} m before" if st["s"] < 0 else f"{st['s']:.1f} m past"
        L = [f"t = {st['t']:.1f} s,  v = {st['v']:.1f} m/s,  {where} the conflict zone"]
        if st["s"] < 0:
            sd = st["v"] ** 2 / 12.0
            L.append("stopping distance %.1f m vs %.1f m: %s" % (sd, -st["s"], "CAN STOP" if sd <= -st["s"] else "CANNOT STOP"))
        if not st.get("final"):
            L.append(f"visible road behind the building: {st['vis_m']:.0f} m")
            L.append(f"attention on THE car: {st['att'].get(car, 0.0):.2f}" + ("" if car in st["att"] else "  (hidden)"))
        ax.text(0, -0.03, "\n".join(L), transform=ax.transAxes, va="top", fontsize=8.8, color=MUTED)

    picks_c = [(max(0, first_c - 5), "a · inching forward, the car still hidden"),
               (peak_c, "b · the car comes into view: attention on it"),
               (cci, "c · commits")]
    picks_r = [(rci, "a · commits: the car is still hidden"), (first_r, "b · the car comes into view, too late"),
               (len(rs) - 1, "c · impact with that car")]
    for c, (j, ttl) in enumerate(picks_c):
        frame(fig.add_subplot(gs[0, c]), cs[j], ttl, kc)
    for c, (j, ttl) in enumerate(picks_r):
        frame(fig.add_subplot(gs[1, c]), rs[j], ttl, rpid)
    fig.text(0.012, 0.73, f"creeping\n{CREEP}\n({coc})", rotation=90, va="center", ha="center", fontsize=10, color=INK)
    fig.text(0.012, 0.3, f"non-creeping\n{RUSH}\n({roc})", rotation=90, va="center", ha="center", fontsize=10, color=INK)

    ax = fig.add_subplot(gs[:, 3]); ax.set_facecolor(SURF)
    ax.grid(color="#e6e6e3", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    ax.plot(t_c, att_c, color=BLUE, lw=2.4, label="creeping: attention on the car")
    ax.plot(t_r, att_r, color=ORANGE, lw=2.4, label="non-creeping: attention on the car")
    ax.axvline(cs[cci]["t"], color=BLUE, lw=1, ls=(0, (4, 3))); ax.axvline(rs[rci]["t"], color=ORANGE, lw=1, ls=(0, (4, 3)))
    ax.text(cs[cci]["t"], 1.02, " creeping\n commits", color=BLUE, fontsize=8.5, va="bottom")
    ax.text(rs[rci]["t"], 1.02, " non-creeping\n commits", color=ORANGE, fontsize=8.5, va="bottom", ha="right")
    ax.set_ylim(-0.03, 1.12); ax.set_xlabel("time [s]"); ax.set_ylabel("attention on the car that is hit")
    ax.yaxis.set_label_position("right"); ax.yaxis.tick_right()
    ax.legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.35))
    fig.suptitle(f"Attention on one occluded car: none before the point of no return (non-creeping) vs gained while inching forward (creeping); "
                 f"mutual occlusion, seed {seed}", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "Green line and outline width = attention weight (sums to 1 over visible cars). Red outline = hidden from the ego; a hidden "
             "car gets no attention by construction. 'The car' = the car the non-creeping policy hits; it is matched in the creeping run by position "
             "(it does not react to an ego it cannot see, so its path is the same until then).", fontsize=8, color=MUTED, wrap=True)
    out = A.OUT / "fig_pomdp_occluded_attention.png"
    fig.savefig(out, dpi=150, facecolor=SURF)
    print("seed", seed, RUSH, "saved", out)
