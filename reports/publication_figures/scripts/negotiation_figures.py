"""Implicit negotiation figures (MDP section 11), academic style, one graph per file in academic/.

Selection rule (pre-registered): first seed from 620000 where the creeping policy (C5 s0) has a negotiated event with a
priority NPC and succeeds, and the rushing base-reward policy (C4 s0) on the same seed has a forced brake by, or a
collision with, a priority NPC; the same NPC in both runs (matched by position within 1.5 m at the creeping run's
first conflict with it).

Files:
  negotiation_speed_distance_creeping / _rushing : ego and that NPC, speed against position relative to each one's own
      stop line, with the NPC's yield / brake onset marked on both curves.
  negotiation_onsets_creeping / _base : over all 200 episodes x 5 seeds, the ego's position and speed when a priority NPC
      starts to yield (negotiated) or brake (forced) for it, over the arm's mean speed profile.
  negotiation_frame_{creeping,rushing}_{a,b,c} : rendered frames (conflict onset, yield/brake onset, ego clears).
  negotiation_captions.txt : the numbers for the LaTeX captions.

  python negotiation_figures.py [--seed S]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "experiments" / "continuous_ablations")]
import academic_style as S
from academic_style import BLUE, ORANGE, GREEN, INK, MUTED, BAND
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import negotiation as N

CREEP, RUSH = "C5_scratch_creepR_seed0", "C4_scratch_baseR_seed0"
NPC_COL = "#6b6b68"


def load_run(run):
    st = N.load_steps(run)
    ev = pd.read_csv(N.OUT / f"{run}_events.csv")
    return st, ev


def prio_npcs(ev):
    fl = ev.groupby("npc").npc_lane.first()
    return [n for n, l in fl.items() if l in N.PRIORITY_ORIGINS]


def select(seed_only=None):
    cs, ce = load_run(CREEP); rs, re_ = load_run(RUSH)
    for seed in ([seed_only] if seed_only else N.SEEDS):
        c_ev, r_ev = ce[ce.seed == seed], re_[re_.seed == seed]
        c_st, r_st = cs[cs.seed == seed], rs[rs.seed == seed]
        if c_st.empty or c_st.outcome.iloc[0] != "success":
            continue
        for n in prio_npcs(c_ev):
            g = c_ev[c_ev.npc == n]
            if not ((g.kind == "occupancy").any() and not (g.kind == "forced").any()):
                continue
            k0 = int(g.step.min())
            p = c_st[(c_st.vid == n) & (c_st.step == k0)]
            if p.empty:
                continue
            x, y = float(p.x.iloc[0]), float(p.y.iloc[0])
            cand = r_st[(r_st.step == k0) & (r_st.vid != 0)]
            if cand.empty:
                continue
            d = np.hypot(cand.x - x, cand.y - y)
            if d.min() > 1.5:
                continue
            m = int(cand.vid.iloc[int(np.argmin(d.to_numpy()))])
            rg = r_ev[r_ev.npc == m]
            forced = (rg.kind == "forced").any()
            last = r_st[r_st.step == r_st.step.max()]
            ego_l = last[last.vid == 0]; npc_l = last[last.vid == m]
            hit = (r_st.outcome.iloc[0] == "collision" and not npc_l.empty and
                   float(np.hypot(ego_l.x.iloc[0] - npc_l.x.iloc[0], ego_l.y.iloc[0] - npc_l.y.iloc[0])) < 8)
            if forced or hit:
                return seed, n, m
    raise SystemExit("no seed meets the rule")


def onset(ev, n):
    g = ev[ev.npc == n]
    f, o = g[g.kind == "forced"], g[g.kind == "occupancy"]
    if len(f):
        return int(min(f.step.min(), o.step.min() if len(o) else 10 ** 9)), "forced"
    return (int(o.step.min()), "negotiated") if len(o) else (None, None)


def speed_distance(st, ev, n, name, label_ego):
    f, ax = S.fig(S.COL, 2.5)
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    ax.axhspan(0.8, 4.8, color=BAND, lw=0, zorder=0)
    e = st[st.vid == 0].sort_values("step"); c = st[st.vid == n].sort_values("step")
    ax.plot(e.s, e.v, color=BLUE if "creep" in label_ego else ORANGE, label=label_ego)
    ax.plot(c.s, c.v, color=NPC_COL, ls=(0, (4, 1.5)), label="priority car")
    k, kind = onset(ev, n)
    out = {}
    if k is not None:
        ek, ck = e[e.step == k], c[c.step == k]
        mk = "o" if kind == "negotiated" else "X"
        for d, col in ((ek, BLUE if "creep" in label_ego else ORANGE), (ck, NPC_COL)):
            if not d.empty:
                ax.plot(d.s, d.v, mk, ms=5, mfc=col, mec="white", mew=0.7, zorder=5)
        if not ek.empty and not ck.empty:
            ax.annotate("", xy=(float(ck.s.iloc[0]), float(ck.v.iloc[0])), xytext=(float(ek.s.iloc[0]), float(ek.v.iloc[0])),
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, ls=":"))
        out = dict(kind=kind, t=0.2 * k, ego_s=float(ek.s.iloc[0]) if not ek.empty else np.nan,
                   ego_v=float(ek.v.iloc[0]) if not ek.empty else np.nan,
                   npc_s=float(ck.s.iloc[0]) if not ck.empty else np.nan, npc_v=float(ck.v.iloc[0]) if not ck.empty else np.nan)
        w = c[(c.step >= k) & (c.step <= k + 15)]
        out["npc_peak_decel"] = float(np.max(-np.diff(w.v.to_numpy()) / 0.2)) if len(w) > 1 else np.nan
    h = [Line2D([], [], color=BLUE if "creep" in label_ego else ORANGE, label=label_ego),
         Line2D([], [], color=NPC_COL, ls=(0, (4, 1.5)), label="priority car"),
         Line2D([], [], ls="", marker="o", ms=5, mfc=MUTED, mec="white", label="car starts to yield (negotiated)"),
         Line2D([], [], ls="", marker="X", ms=5, mfc=MUTED, mec="white", label="car forced to brake")]
    S.top_legend(ax, h, ncol=2, fontsize=6.3)
    ax.set_xlim(-45, 25); ax.set_ylim(0, 10.5)
    ax.set_xlabel("Position relative to each vehicle's stop line (m)"); ax.set_ylabel("Speed (m/s)")
    S.save(f, name)
    return out


def onsets(arm_prefix, name, col):
    from negotiation import classify
    f, ax = S.fig(S.COL, 2.5)
    ax.axvline(0, color=MUTED, lw=0.6, ls=(0, (3, 2)))
    ax.axhspan(0.8, 4.8, color=BAND, lw=0, zorder=0)
    grid = np.arange(-40, 26, 1.0); prof = []
    V = []
    for s in range(5):
        run = f"{arm_prefix}{s}"
        st, ev = load_run(run)
        _, v = classify(st, ev)
        V.append(v)
        for _, e in st[st.vid == 0].groupby("seed"):
            e = e.sort_values("step"); x = np.maximum.accumulate(e.s.to_numpy())
            ok = (grid >= x.min()) & (grid <= x.max()); row = np.full(len(grid), np.nan)
            row[ok] = np.interp(grid[ok], x, e.v.to_numpy()); prof.append(row)
    P = np.array(prof); k = np.sum(~np.isnan(P), 0) >= 50
    ax.plot(grid[k], np.nanmean(P, 0)[k], color=col, lw=1.3, label="mean ego speed")
    V = pd.concat(V)
    for kind, mk, c in (("negotiated", "o", GREEN), ("forced", "X", "#c62828")):
        d = V[V.kind == kind]
        ax.plot(d.ego_s_onset, d.ego_v_onset, mk, ms=2.6, mfc=c, mec="none", alpha=0.55,
                label=f"{'car yields (negotiated)' if kind == 'negotiated' else 'car forced to brake'}, n = {len(d)}")
    ax.set_xlim(-40, 25); ax.set_ylim(0, 10.5)
    ax.set_xlabel("Ego position relative to the stop line (m)"); ax.set_ylabel("Ego speed (m/s)")
    S.top_legend(ax, ncol=2, fontsize=6.3, markerscale=1.8)
    S.save(f, name)
    return V


def frames(run, seed, npc_step_ids, tag, picks):
    """Re-run one episode with rendering and save the picked steps, NPC of interest ringed."""
    import cv2
    from stable_baselines3 import PPO
    from creeping.route_continuous import ContinuousRouteConfig, make_continuous_env
    os.environ.pop("SDL_VIDEODRIVER", None)
    env = make_continuous_env(ContinuousRouteConfig(), render_mode="rgb_array")
    env.unwrapped.config.update(offscreen_rendering=True, screen_width=1200, screen_height=900)
    pol = PPO.load(json.loads((N.A / run / "selection" / "selected.json").read_text())["ckpt"], device="cpu")
    keep = []
    rows, ev, oc = N.episode(env, pol, seed, keep_frames=keep)
    env.close()
    # vehicle ids differ between processes: match the NPC by position at the first picked step
    st = pd.DataFrame(rows)
    for letter, k in zip("abc", picks):
        k = min(k, len(keep) - 1)
        _, img, pix, centre = keep[k]
        target = npc_step_ids.get(k)
        img = img.copy()
        if target is not None:
            row = st[(st.step == k) & (st.vid != 0)]
            d = np.hypot(row.x - target[0], row.y - target[1])
            if len(d) and d.min() < 1.5:
                vid = int(row.vid.iloc[int(np.argmin(d.to_numpy()))])
                if vid in pix:
                    cv2.circle(img, tuple(int(c) for c in pix[vid]), 26, (90, 90, 90), 3, cv2.LINE_AA)
        if 0 in pix:
            cv2.circle(img, tuple(int(c) for c in pix[0]), 26, (42, 120, 214), 3, cv2.LINE_AA)
        cx, cy = (int(c) for c in centre); h, w = img.shape[:2]
        crop = img[max(0, cy - 300): min(h, cy + 300), max(0, cx - 400): min(w, cx + 400)]
        fig = plt.figure(figsize=(S.COL, S.COL * crop.shape[0] / crop.shape[1]))
        ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(crop); ax.axis("off")
        S.save(fig, f"negotiation_frame_{tag}_{letter}")
    return oc


if __name__ == "__main__":
    seed_only = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else None
    seed, nc, nr = select(seed_only)
    cs, ce = load_run(CREEP); rs, re_ = load_run(RUSH)
    cs, ce, rs, re_ = cs[cs.seed == seed], ce[ce.seed == seed], rs[rs.seed == seed], re_[re_.seed == seed]
    cap = [f"seed {seed}"]
    a = speed_distance(cs, ce, nc, "negotiation_speed_distance_creeping", "ego, creeping reward")
    b = speed_distance(rs, re_, nr, "negotiation_speed_distance_rushing", "ego, base reward (rushing)")
    cap += [f"creeping: {a}", f"rushing: {b}", f"rushing outcome: {rs.outcome.iloc[0]}"]
    Vc = onsets("C5_scratch_creepR_seed", "negotiation_onsets_creeping", BLUE)
    Vb = onsets("C4_scratch_baseR_seed", "negotiation_onsets_base", ORANGE)
    for nm, V in (("creeping", Vc), ("base", Vb)):
        cap.append(f"{nm} onsets: " + V.groupby("kind")[["ego_s_onset", "ego_v_onset", "npc_peak_decel"]].median().round(2).to_dict().__repr__()
                   + f" counts {V.kind.value_counts().to_dict()}")
    # frames: conflict onset, yield/brake onset, ego clears (first step past +17 m, or the last step)
    for tag, st, ev, n, run in (("creeping", cs, ce, nc, CREEP), ("rushing", rs, re_, nr, RUSH)):
        k1 = int(ev[ev.npc == n].step.min()); k2, _ = onset(ev, n)
        e = st[st.vid == 0].sort_values("step"); past = e[e.s > 17]
        k3 = int(past.step.iloc[0]) if len(past) else int(e.step.max())
        tr = st[st.vid == n].set_index("step")
        ids = {k: (float(tr.loc[k].x), float(tr.loc[k].y)) for k in (k1, k2, k3) if k in tr.index}
        frames(run, seed, ids, tag, [k1, k2, k3])
        cap.append(f"{tag} frames at t = {0.2 * k1:.1f}, {0.2 * k2:.1f}, {0.2 * k3:.1f} s")
    (S.OUT / "negotiation_captions.txt").write_text("\n".join(cap), encoding="utf-8")
    print("\n".join(cap))
